"""
Stage 1: pretrain the network with masked word prediction (MLM).
From the root: python -m model.pretrain --config base --tokens 500000000
If it stops, run the same command with --resume; it continues where it stopped.
Output: model/weights/pretrained.pt, log: model/weights/pretrain.log
"""
# Standard Python tools: argparse reads command line options, math checks for NaN,
# os handles files and folders, time measures how long things take.
import argparse
import math
import os
import time

# PyTorch (the deep learning library) and its functions, e.g. cross_entropy for the loss.
import torch
import torch.nn.functional as F

# Our own project files: config settings, the model, the data pipeline and helper functions.
from model.config import get_config
from model.network import Encoder, count_params
from model.data import TokenStream, mlm_mask
from model.train_utils import (
    set_seed, get_rng_state, set_rng_state, get_lr, save_checkpoint,
    load_latest, Logger, wait_if_hot, file_hash,
)

TOKENIZER = "model/weights/tokenizer.json"  # the tokenizer file (turns words into numbers)
DIR = "model/weights"                       # folder where all weights and logs are saved
PREFIX = "pretrain"                         # name prefix for checkpoint files
LONG_LEN = 512  # length used in the last part of training


def read_args():
    # Reads the options typed on the command line. Each add_argument is one option.
    p = argparse.ArgumentParser(description="Stage 1: MLM pretraining")
    p.add_argument("--config", default="base", choices=["base", "pilot"])  # which model size to use
    p.add_argument("--data", default="model/data_set/tokens.bin")          # file with the token numbers
    p.add_argument("--tokens", type=int, default=500_000_000, help="total token target")  # how much text to train on
    p.add_argument("--batch", type=int, default=16)   # sequences per micro-step
    p.add_argument("--accum", type=int, default=16)   # micro-steps added up before one update
    p.add_argument("--length", type=int, default=256) # tokens per sequence in the short phase
    p.add_argument("--long-frac", type=float, default=0.1, help="fraction of steps at length 512 (at the end)")
    p.add_argument("--lr", type=float, default=3e-4)  # learning rate: how big each update step is
    p.add_argument("--warmup", type=int, default=1500)  # steps where lr slowly rises to full value
    p.add_argument("--fp16", action="store_true")     # use 16-bit numbers to save memory and time
    p.add_argument("--resume", action="store_true")   # continue from the last saved checkpoint
    p.add_argument("--save-min", type=float, default=15, help="save interval (minutes)")
    p.add_argument("--speed-test", type=int, default=0, help="run N steps, print speed, exit without saving")
    return p.parse_args()  # read the options and return them


def make_state(model, opt, scaler, step, lr_mult, config_name, tok_hash, total, long_start):
    # Packs everything needed to continue training later into one dictionary.
    return {
        "model": model.state_dict(),        # the model weights
        "opt": opt.state_dict(),            # optimizer memory (needed for smooth continuation)
        "scaler": scaler.state_dict(),      # fp16 scaler state (empty when not using fp16)
        "step": step,                       # which training step we are at
        "lr_mult": lr_mult,                 # extra lr factor, lowered after NaN errors
        "total": total,            # schedule is saved in the checkpoint; on resume it is read from here, not the CLI
        "long_start": long_start,           # step where the long-length phase begins
        "rng": get_rng_state(),             # random number state, so randomness continues the same way
        "config_name": config_name,         # saved so we can check the config matches on resume
        "tokenizer_hash": tok_hash,         # saved so we can check the tokenizer matches on resume
    }


def restore_state(state, model, opt, scaler):
    # Puts back the saved model, optimizer, scaler and random state.
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    # In fp32 saves the scaler state is empty, so it is not loaded then.
    if state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    set_rng_state(state["rng"])


def main():
    a = read_args()                                  # read the command line options
    cfg = get_config(a.config)                       # model settings for the chosen config
    cuda = torch.cuda.is_available()                 # True if an NVIDIA GPU can be used
    device = torch.device("cuda" if cuda else "cpu") # run on GPU if available, else CPU
    fp16 = a.fp16 and cuda                           # fp16 only works on GPU, so turn it off on CPU

    if not os.path.exists(TOKENIZER):                # stop early if the tokenizer is missing
        raise SystemExit(f"No tokenizer: {TOKENIZER}. Train the tokenizer first.")
    tok_hash = file_hash(TOKENIZER)                  # fingerprint of the tokenizer file, to detect changes
    set_seed(0)                                      # fixed random seed, so runs are repeatable
    os.makedirs(DIR, exist_ok=True)                  # create the output folder if it does not exist

    model = Encoder(cfg)                             # build the empty neural network
    model.use_checkpoint = True                      # gradient checkpointing: recompute parts instead of storing them, saves GPU memory
    model.to(device)                                 # move the model to GPU or CPU
    print(f"params: {count_params(model):,}  device: {device}  fp16: {fp16}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)  # optimizer: updates the weights
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)  # GradScaler: scales the loss so fp16 gradients do not vanish
    stream = TokenStream(a.data, seed=0)             # reads batches of token numbers from the data file

    # Schedule: total steps, computed from the token target.
    # A short-phase step handles batch*accum*length tokens. The long phase (last long-frac)
    # has half the batch, twice the accum and length 512, so tokens per step are about 2x.
    # Total steps = token target / average tokens per step (weighted average of the two phases).
    # The speed test runs one length only, there is no long phase.
    short_tok = a.batch * a.accum * a.length              # tokens in one step, short phase
    long_tok = max(1, a.batch // 2) * (a.accum * 2) * LONG_LEN  # tokens in one step, long phase (about 2x)
    if a.speed_test:
        total = a.speed_test                         # speed test: just run N steps
        long_start = total                           # speed test: no long phase, so start it at the end
    else:
        avg_tok = (1 - a.long_frac) * short_tok + a.long_frac * long_tok  # average tokens per step
        total = max(1, round(a.tokens / avg_tok))    # how many steps are needed to reach the token target
        long_start = int(total * (1 - a.long_frac))  # the step where the long phase starts

    step = 0                                         # current step number
    lr_mult = 1.0                                    # extra lr factor (changes only after NaN errors)
    nan_count = 0                                    # how many NaN errors happened so far
    done_tok = 0                                     # how many tokens were processed so far
    last_save = time.time()                          # time of the last checkpoint save
    log_name = "pretrain_speed.log" if a.speed_test else "pretrain.log"  # log file name
    logger = Logger(os.path.join(DIR, log_name))     # object that writes progress lines to the log file

    if a.resume and not a.speed_test:                # continue from an old checkpoint if asked
        state = load_latest(DIR, PREFIX)             # load the newest checkpoint, or None if none exists
        if state is None:
            print("No checkpoint, starting from scratch.")
        else:
            if state["config_name"] != a.config or state["tokenizer_hash"] != tok_hash:
                raise SystemExit("Checkpoint was made with a different config or tokenizer. Not resuming.")
            restore_state(state, model, opt, scaler)  # put back the model, optimizer and random state
            step = state["step"]                     # continue from the saved step
            lr_mult = state.get("lr_mult", 1.0)      # restore the lr factor (default 1.0 if missing)
            # The schedule comes from the checkpoint, so changed CLI args do not shift the step count.
            total = state.get("total", total)
            long_start = state.get("long_start", long_start)
            print(f"Resuming: step {step}, schedule total {total}, long phase {long_start}")

    # Starting save (step 0 or resume point). If NaN happens before the first interval, we go back here.
    if not a.speed_test:
        save_checkpoint(DIR, PREFIX, make_state(model, opt, scaler, step, lr_mult, a.config, tok_hash, total, long_start))

    start_step = step                                # remember where this run started (for speed math)
    t0 = time.time()                                 # start time of this run (for speed math)
    while step < total:                              # main training loop: one loop = one optimizer update
        long = step >= long_start                    # True once we are in the long-length phase
        seq = LONG_LEN if long else a.length         # sequence length for this step
        bs = max(1, a.batch // 2) if long else a.batch      # half batch for memory
        acc = a.accum * 2 if long else a.accum              # double accum

        wait_if_hot()                                # pause if the GPU is too hot
        lr = get_lr(step, total, a.warmup, a.lr) * lr_mult  # learning rate for this step (warmup, then decay)
        for g in opt.param_groups:                   # put the new learning rate into the optimizer
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)              # clear old gradients before computing new ones
        loss_sum = 0.0                               # total loss of this step, summed over micro-steps
        for micro in range(acc):                     # gradient accumulation: run several small batches
            # before one update. This gives a big effective batch without using a lot of memory.
            ids = stream.batch(step, micro, bs, seq) # get token numbers for this micro-batch
            inp, sel, target = mlm_mask(ids, cfg.vocab)  # hide some words: inp has the hidden version,
            # sel marks which positions are hidden, target has the true words
            inp = inp.to(device)                     # move each tensor to GPU or CPU
            sel = sel.to(device)
            target = target.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):  # use fp16 math where safe
                hidden = model(inp)                  # run the network: get a vector for each token
                logits = model.mlm_logits(hidden, sel)  # predict the hidden words only
            loss = F.cross_entropy(logits.float(), target) / acc  # error of the guesses, divided by acc
            # so that the sum over all micro-steps is the average
            scaler.scale(loss).backward()            # compute gradients (scaled for fp16 safety)
            loss_sum += loss.item()                  # add this micro-step loss to the total as a plain number

        # NaN: go back to the last good checkpoint and halve the lr multiplier (at most 3 times).
        # The multiplier lives in lr_mult outside the loop and is not loaded from the checkpoint,
        # so it piles up on each NaN (0.5, 0.25, 0.125).
        if not math.isfinite(loss_sum):              # NaN or infinity: training went bad
            nan_count += 1                           # count this error
            print(f"WARNING: step {step} loss NaN ({nan_count} so far)")
            state = load_latest(DIR, PREFIX)         # load the last good checkpoint
            if nan_count > 3 or state is None:       # give up after 3 recoveries or if no checkpoint exists
                raise SystemExit("NaN loss could not be recovered. Stopped.")
            restore_state(state, model, opt, scaler) # go back to the saved weights
            step = state["step"]                     # go back to the saved step number
            lr_mult *= 0.5                           # lower the learning rate to make training calmer
            print(f"Back to last checkpoint: step {step}, lr mult {lr_mult}")
            continue                                 # skip the update and try again from the saved point

        scaler.unscale_(opt)                         # undo the fp16 scaling before clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping: limit big gradients to size 1.0
        scaler.step(opt)                             # update the weights (skipped if fp16 found inf values)
        scaler.update()                              # adjust the scale factor for the next step
        step += 1                                    # one step is done
        done_tok += bs * acc * seq                   # count the tokens used in this step

        if step % 100 == 0 or step == total:         # every 100 steps, and at the very end, write a log line
            elapsed = max(time.time() - t0, 1e-9)    # seconds since this run started (avoid divide by zero)
            step_rate = (step - start_step) / elapsed    # steps per second
            tok_s = done_tok / elapsed               # tokens per second
            left_s = (total - step) / max(step_rate, 1e-9)  # estimated seconds left
            logger.log(step, loss_sum, tok_s, left_s, lr=lr, long=int(long))

        if not a.speed_test and time.time() - last_save >= a.save_min * 60:  # save every few minutes
            save_checkpoint(DIR, PREFIX, make_state(model, opt, scaler, step, lr_mult, a.config, tok_hash, total, long_start))
            last_save = time.time()                  # reset the save timer
            print(f"Checkpoint saved: step {step}")

    if a.speed_test:                                 # speed test: print the results and stop, no saving
        if cuda:
            torch.cuda.synchronize()                 # wait for GPU work to finish before stopping the clock
        elapsed = max(time.time() - t0, 1e-9)        # total time of the test
        print(f"SPEED: {done_tok / elapsed:,.0f} tok/s, {step} steps, {elapsed:.1f} s")
        if cuda:
            print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")  # most GPU memory used
        return

    save_checkpoint(DIR, PREFIX, make_state(model, opt, scaler, step, lr_mult, a.config, tok_hash, total, long_start))  # final checkpoint

    # Final weights: write to a .tmp file first, then rename. If the power goes out
    # in the middle, the old pretrained.pt is not broken.
    path = os.path.join(DIR, "pretrained.pt")        # final output file
    torch.save({"model": model.state_dict(), "config_name": a.config, "tokenizer_hash": tok_hash}, path + ".tmp")
    os.replace(path + ".tmp", path)                  # rename .tmp to the real name (atomic)
    print(f"Done. Weights: {path}")


if __name__ == "__main__":                           # run main() only when this file is started directly
    main()
