import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model.config import get_config
from model.data import PairData
from model.network import Encoder
from model.train_utils import (Logger, file_hash, save_checkpoint, get_lr, get_rng_state, set_rng_state,
                               load_latest, set_seed)

WEIGHTS = Path(__file__).resolve().parent / "weights"
CKPT = WEIGHTS / "ckpt"
TOKENIZER = WEIGHTS / "tokenizer.json"
PREFIX = "finetune"


def read_args():
    p = argparse.ArgumentParser(description="Stage 2: InfoNCE pair training")
    p.add_argument("--config", default="base", choices=["base", "pilot"])
    p.add_argument("--pretrained", default=str(WEIGHTS / "pretrained.pt"))
    p.add_argument("--pairs", nargs="+", required=True, help="pair jsonl files")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--length", type=int, default=256,
                   help="PDF chunks are long, inference uses 512; lower this if memory is not enough")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-min", type=float, default=15)
    return p.parse_args()


def make_state(step, model, opt, scaler, config_name, tok_hash):
    return {
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "rng": get_rng_state(),
        "config_name": config_name,
        "tokenizer_hash": tok_hash,
    }


def main():
    a = read_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = a.fp16 and device == "cuda"
    set_seed(0)

    pre = torch.load(a.pretrained, map_location="cpu", weights_only=False)
    if pre["config_name"] != a.config:
        sys.exit(f"Config mismatch: pretraining {pre['config_name']}, requested {a.config}")
    tok_hash = file_hash(str(TOKENIZER))
    if pre["tokenizer_hash"] != tok_hash:
        sys.exit("Tokenizer changed: pretraining and tokenizer.json do not match.")

    model = Encoder(get_config(a.config)).to(device)
    model.load_state_dict(pre["model"])
    model.use_checkpoint = True
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(device, enabled=fp16)
    data = PairData(a.pairs, tokenizer_path=str(TOKENIZER), max_len=a.length)

    start = 0
    if a.resume:
        state = load_latest(CKPT, PREFIX)
        if state is not None:
            if state["config_name"] != a.config or state["tokenizer_hash"] != tok_hash:
                sys.exit("Checkpoint was made with a different config or tokenizer. Not resuming.")
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            if state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            set_rng_state(state["rng"])
            start = state["step"] + 1
            print(f"Resuming from step {start}")

    logger = Logger(WEIGHTS / "finetune.log")
    last_save = time.time()
    t0 = time.time()
    count = 0
    model.train()
    for step in range(start, a.steps):
        ids_a, real_a, ids_b, real_b = data.batch(step, a.batch)
        ids_a, real_a = ids_a.to(device), real_a.to(device)
        ids_b, real_b = ids_b.to(device), real_b.to(device)

        lr = get_lr(step, a.steps, a.warmup, a.lr)
        for group in opt.param_groups:
            group["lr"] = lr

        with torch.autocast(device, dtype=torch.float16, enabled=fp16):
            ea = model.embed(ids_a, real_a)
            eb = model.embed(ids_b, real_b)
        scores = (ea.float() @ eb.float().T) / a.temperature
        y = torch.arange(scores.size(0), device=device)
        loss = (F.cross_entropy(scores, y) + F.cross_entropy(scores.T, y)) / 2

        loss_val = loss.item()
        if not math.isfinite(loss_val):
            sys.exit(f"Step {step}: loss NaN. Use --resume to go back to the last checkpoint and lower lr.")

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        count += 1
        if step % 100 == 0 or step == a.steps - 1:
            elapsed = time.time() - t0
            sec_step = elapsed / count
            tok_s = 2 * a.batch * a.length / sec_step
            logger.log(step, loss_val, tok_s, (a.steps - step - 1) * sec_step, lr=lr)

        if time.time() - last_save > a.save_min * 60:
            save_checkpoint(CKPT, PREFIX, make_state(step, model, opt, scaler, a.config, tok_hash))
            last_save = time.time()

    out = WEIGHTS / "own-v1.pt"
    tmp = WEIGHTS / "own-v1.pt.tmp"
    torch.save({"model": model.state_dict(), "config_name": a.config, "tokenizer_hash": tok_hash}, tmp)
    os.replace(tmp, out)
    print(f"Done: {out}")


if __name__ == "__main__":
    main()
