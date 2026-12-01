import argparse
import math
import os
import time

import torch
import torch.nn.functional as F

from model.config import get_config
from model.network import Encoder, count_params
from model.data import TokenStream, mlm_mask
from model.train_utils import (
    set_seed, get_rng_state, set_rng_state, get_lr, save_checkpoint,
    load_latest, Logger, file_hash,
)

TOKENIZER = "model/weights/tokenizer.json"
DIR = "model/weights"
PREFIX = "pretrain"
LONG_LEN = 512


def read_args():
    p = argparse.ArgumentParser(description="Stage 1: MLM pretraining")
    p.add_argument("--config", default="base", choices=["base", "pilot"])
    p.add_argument("--data", default="model/data_set/tokens.bin")
    p.add_argument("--tokens", type=int, default=500_000_000, help="total token target")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=16)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--long-frac", type=float, default=0.1, help="fraction of steps at length 512 (at the end)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1500)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-min", type=float, default=15, help="save interval (minutes)")
    p.add_argument("--speed-test", type=int, default=0, help="run N steps, print speed, exit without saving")
    return p.parse_args()


def make_state(model, opt, scaler, step, lr_mult, config_name, tok_hash, total, long_start):
    return {
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "lr_mult": lr_mult,
        "total": total,
        "long_start": long_start,
        "rng": get_rng_state(),
        "config_name": config_name,
        "tokenizer_hash": tok_hash,
    }


def restore_state(state, model, opt, scaler):
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    if state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    set_rng_state(state["rng"])


def main():
    a = read_args()
    cfg = get_config(a.config)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    fp16 = a.fp16 and cuda

    if not os.path.exists(TOKENIZER):
        raise SystemExit(f"No tokenizer: {TOKENIZER}. Train the tokenizer first.")
    tok_hash = file_hash(TOKENIZER)
    set_seed(0)
    os.makedirs(DIR, exist_ok=True)

    model = Encoder(cfg)
    model.use_checkpoint = True
    model.to(device)
    print(f"params: {count_params(model):,}  device: {device}  fp16: {fp16}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    stream = TokenStream(a.data, seed=0)

    short_tok = a.batch * a.accum * a.length
    long_tok = max(1, a.batch // 2) * (a.accum * 2) * LONG_LEN
    if a.speed_test:
        total = a.speed_test
        long_start = total
    else:
        avg_tok = (1 - a.long_frac) * short_tok + a.long_frac * long_tok
        total = max(1, round(a.tokens / avg_tok))
        long_start = int(total * (1 - a.long_frac))

    step = 0
    lr_mult = 1.0
    nan_count = 0
    done_tok = 0
    last_save = time.time()
    log_name = "pretrain_speed.log" if a.speed_test else "pretrain.log"
    logger = Logger(os.path.join(DIR, log_name))

    if a.resume and not a.speed_test:
        state = load_latest(DIR, PREFIX)
        if state is None:
            print("No checkpoint, starting from scratch.")
        else:
            if state["config_name"] != a.config or state["tokenizer_hash"] != tok_hash:
                raise SystemExit("Checkpoint was made with a different config or tokenizer. Not resuming.")
            restore_state(state, model, opt, scaler)
            step = state["step"]
            lr_mult = state.get("lr_mult", 1.0)
            total = state.get("total", total)
            long_start = state.get("long_start", long_start)
            print(f"Resuming: step {step}, schedule total {total}, long phase {long_start}")

    if not a.speed_test:
        save_checkpoint(DIR, PREFIX, make_state(model, opt, scaler, step, lr_mult, a.config, tok_hash, total, long_start))

    start_step = step
    t0 = time.time()
    while step < total:
        long = step >= long_start
        seq = LONG_LEN if long else a.length
        bs = max(1, a.batch // 2) if long else a.batch
        acc = a.accum * 2 if long else a.accum

        lr = get_lr(step, total, a.warmup, a.lr) * lr_mult
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro in range(acc):
            ids = stream.batch(step, micro, bs, seq)
            inp, sel, target = mlm_mask(ids, cfg.vocab)
            inp = inp.to(device)
            sel = sel.to(device)
            target = target.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                hidden = model(inp)
                logits = model.mlm_logits(hidden, sel)
            loss = F.cross_entropy(logits.float(), target) / acc
            scaler.scale(loss).backward()
            loss_sum += loss.item()

        if not math.isfinite(loss_sum):
            nan_count += 1
            print(f"WARNING: step {step} loss NaN ({nan_count} so far)")
            state = load_latest(DIR, PREFIX)
            if nan_count > 3 or state is None:
                raise SystemExit("NaN loss could not be recovered. Stopped.")
            restore_state(state, model, opt, scaler)
            step = state["step"]
            lr_mult *= 0.5
            print(f"Back to last checkpoint: step {step}, lr mult {lr_mult}")
            continue

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        done_tok += bs * acc * seq

        if step % 100 == 0 or step == total:
            elapsed = max(time.time() - t0, 1e-9)
            step_rate = (step - start_step) / elapsed
            tok_s = done_tok / elapsed
            left_s = (total - step) / max(step_rate, 1e-9)
            logger.log(step, loss_sum, tok_s, left_s, lr=lr, long=int(long))

        if not a.speed_test and time.time() - last_save >= a.save_min * 60:
            save_checkpoint(DIR, PREFIX, make_state(model, opt, scaler, step, lr_mult, a.config, tok_hash, total, long_start))
            last_save = time.time()
            print(f"Checkpoint saved: step {step}")

    if a.speed_test:
        if cuda:
            torch.cuda.synchronize()
        elapsed = max(time.time() - t0, 1e-9)
        print(f"SPEED: {done_tok / elapsed:,.0f} tok/s, {step} steps, {elapsed:.1f} s")
        if cuda:
            print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
        return

    save_checkpoint(DIR, PREFIX, make_state(model, opt, scaler, step, lr_mult, a.config, tok_hash, total, long_start))

    path = os.path.join(DIR, "pretrained.pt")
    torch.save({"model": model.state_dict(), "config_name": a.config, "tokenizer_hash": tok_hash}, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"Done. Weights: {path}")


if __name__ == "__main__":
    main()
