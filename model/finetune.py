"""Stage 2: contrastive learning (InfoNCE) with matched pairs. Takes the stage 1 weights (pretrained.pt).

Run (from root):
    python -m model.finetune --pairs model/data_set/pairs_wiki_tr.jsonl model/data_set/pairs_pdf.jsonl
Output: model/weights/own-v1.pt. Checkpoints are in model/weights/ckpt/, resume with --resume.
"""
# Standard Python tools: argparse reads command line options, math checks for NaN,
# os handles files, sys exits the program, time measures speed, Path handles file paths.
import argparse
import math
import os
import sys
import time
from pathlib import Path

# PyTorch (the deep learning library) and its functions, e.g. cross_entropy for the loss.
import torch
import torch.nn.functional as F

# Our own project files: config, pair data, the model and helper functions.
from model.config import get_config
from model.data import PairData
from model.network import Encoder
from model.train_utils import (Logger, file_hash, save_checkpoint, get_lr, get_rng_state, set_rng_state,
                               load_latest, wait_if_hot, set_seed)

WEIGHTS = Path(__file__).resolve().parent / "weights"  # folder with the weights (this file's folder + weights)
CKPT = WEIGHTS / "ckpt"                                # folder for checkpoints
TOKENIZER = WEIGHTS / "tokenizer.json"                 # the tokenizer file (turns words into numbers)
PREFIX = "finetune"                                    # name prefix for checkpoint files


def read_args():
    # Reads the options typed on the command line. Each add_argument is one option.
    p = argparse.ArgumentParser(description="Stage 2: InfoNCE pair training")
    p.add_argument("--config", default="base", choices=["base", "pilot"])  # which model size to use
    p.add_argument("--pretrained", default=str(WEIGHTS / "pretrained.pt"))  # stage 1 weights to start from
    p.add_argument("--pairs", nargs="+", required=True, help="pair jsonl files")  # one or more pair files
    p.add_argument("--batch", type=int, default=64)  # pairs per step; also sets how many negatives there are
    p.add_argument("--length", type=int, default=256,
                   help="PDF chunks are long, inference uses 512; lower this if memory is not enough")
    p.add_argument("--steps", type=int, default=3000)     # total number of training steps
    p.add_argument("--lr", type=float, default=2e-5)      # learning rate: how big each update step is
    p.add_argument("--warmup", type=int, default=100)     # steps where lr slowly rises to full value
    p.add_argument("--temperature", type=float, default=0.05)  # lower = sharper scores, pushes matches apart more
    p.add_argument("--fp16", action="store_true")         # use 16-bit numbers to save memory and time
    p.add_argument("--resume", action="store_true")       # continue from the last saved checkpoint
    p.add_argument("--save-min", type=float, default=15)  # save interval in minutes
    return p.parse_args()  # read the options and return them


def make_state(step, model, opt, scaler, config_name, tok_hash):
    """Content of a checkpoint."""
    # Packs everything needed to continue training later into one dictionary.
    return {
        "model": model.state_dict(),        # the model weights
        "opt": opt.state_dict(),            # optimizer memory (needed for smooth continuation)
        "scaler": scaler.state_dict(),      # fp16 scaler state (empty when not using fp16)
        "step": step,                       # which training step we are at
        "rng": get_rng_state(),             # random number state, so randomness continues the same way
        "config_name": config_name,         # saved so we can check the config matches on resume
        "tokenizer_hash": tok_hash,         # saved so we can check the tokenizer matches on resume
    }


def main():
    a = read_args()                                       # read the command line options
    device = "cuda" if torch.cuda.is_available() else "cpu"  # use GPU if available, else CPU
    fp16 = a.fp16 and device == "cuda"                    # fp16 only works on GPU, so turn it off on CPU
    set_seed(0)                                           # fixed random seed, so runs are repeatable

    pre = torch.load(a.pretrained, map_location="cpu", weights_only=False)  # load stage 1 weights (on CPU first)
    if pre["config_name"] != a.config:                    # the saved model must match the requested config
        sys.exit(f"Config mismatch: pretraining {pre['config_name']}, requested {a.config}")
    tok_hash = file_hash(str(TOKENIZER))                  # fingerprint of the tokenizer file, to detect changes
    if pre["tokenizer_hash"] != tok_hash:                 # the tokenizer must be the same one used in stage 1
        sys.exit("Tokenizer changed: pretraining and tokenizer.json do not match.")

    model = Encoder(get_config(a.config)).to(device)      # build the network and move it to GPU or CPU
    model.load_state_dict(pre["model"])                   # copy the stage 1 weights into it (start point)
    # Gradient checkpointing: recompute parts instead of storing them, to save GPU memory.
    model.use_checkpoint = True  # saves memory (4 GB GPU)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)  # optimizer: updates the weights
    scaler = torch.amp.GradScaler(device, enabled=fp16)   # GradScaler: scales the loss so fp16 gradients do not vanish
    data = PairData(a.pairs, tokenizer_path=str(TOKENIZER), max_len=a.length)  # reads the matched text pairs

    start = 0                                             # step to begin from (0 unless resuming)
    if a.resume:                                          # continue from an old checkpoint if asked
        state = load_latest(CKPT, PREFIX)                 # load the newest checkpoint, or None if none exists
        if state is not None:
            if state["config_name"] != a.config or state["tokenizer_hash"] != tok_hash:
                sys.exit("Checkpoint was made with a different config or tokenizer. Not resuming.")
            model.load_state_dict(state["model"])         # put back the model weights
            opt.load_state_dict(state["opt"])             # put back the optimizer memory
            # Put back the scaler only if it was saved (fp32 saves have it empty).
            if state.get("scaler"):  # empty in fp32 saves; then it is not loaded
                scaler.load_state_dict(state["scaler"])
            set_rng_state(state["rng"])                   # put back the random state
            start = state["step"] + 1                     # continue from the step after the saved one
            print(f"Resuming from step {start}")

    # Note: gradient accumulation is not used. The number of negatives is set by the batch size,
    # accumulation would not raise it. That is why the batch stays at 64.
    logger = Logger(WEIGHTS / "finetune.log")             # object that writes progress lines to the log file
    last_save = time.time()                               # time of the last checkpoint save
    t0 = time.time()                                      # start time (for speed math)
    count = 0                                             # number of steps done in this run (for speed math)
    model.train()                                         # switch the model to training mode
    for step in range(start, a.steps):                    # main training loop: one loop = one update
        if step % 20 == 0:                                # every 20 steps, check the GPU temperature
            wait_if_hot()                                 # pause if the GPU is too hot

        ids_a, real_a, ids_b, real_b = data.batch(step, a.batch)  # get a batch: texts A and matching texts B
        # ids = token numbers, real = which tokens are real (not padding)
        ids_a, real_a = ids_a.to(device), real_a.to(device)  # move batch A to GPU or CPU
        ids_b, real_b = ids_b.to(device), real_b.to(device)  # move batch B to GPU or CPU

        lr = get_lr(step, a.steps, a.warmup, a.lr)        # learning rate for this step (warmup, then decay)
        for group in opt.param_groups:                    # put the new learning rate into the optimizer
            group["lr"] = lr

        with torch.autocast(device, dtype=torch.float16, enabled=fp16):  # use fp16 math where safe
            ea = model.embed(ids_a, real_a)               # turn each text A into one vector (embedding)
            eb = model.embed(ids_b, real_b)               # turn each text B into one vector (embedding)
        # Vectors are already normalized. Score = similarity / temperature. The diagonal is the correct match.
        # Row i of the scores compares text A[i] with every text B. Item i in B is its real match (diagonal).
        scores = (ea.float() @ eb.float().T) / a.temperature  # similarity of every A with every B, divided by temperature
        y = torch.arange(scores.size(0), device=device)  # labels 0,1,2,...: the correct answer for row i is column i
        # InfoNCE loss: symmetric. A to B and B to A, then the average of both.
        loss = (F.cross_entropy(scores, y) + F.cross_entropy(scores.T, y)) / 2  # the error, same idea in both directions

        loss_val = loss.item()                            # the loss as a plain number
        if not math.isfinite(loss_val):                   # NaN or infinity: training went bad
            sys.exit(f"Step {step}: loss NaN. Use --resume to go back to the last checkpoint and lower lr.")

        opt.zero_grad(set_to_none=True)                   # clear old gradients before computing new ones
        scaler.scale(loss).backward()                     # compute gradients (scaled for fp16 safety)
        scaler.unscale_(opt)                              # undo the fp16 scaling before clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping: limit big gradients to size 1.0
        scaler.step(opt)                                  # update the weights (skipped if fp16 found inf values)
        scaler.update()                                   # adjust the scale factor for the next step

        count += 1                                        # one more step done in this run
        if step % 100 == 0 or step == a.steps - 1:        # every 100 steps, and at the last step, write a log line
            elapsed = time.time() - t0                    # seconds since this run started
            sec_step = elapsed / count                    # average seconds per step
            # Rough tok/s: both arms have batch * length tokens (padding included).
            tok_s = 2 * a.batch * a.length / sec_step     # tokens per second (rough estimate)
            logger.log(step, loss_val, tok_s, (a.steps - step - 1) * sec_step, lr=lr)  # last number: estimated seconds left

        if time.time() - last_save > a.save_min * 60:     # save a checkpoint every few minutes
            save_checkpoint(CKPT, PREFIX, make_state(step, model, opt, scaler, a.config, tok_hash))
            last_save = time.time()                       # reset the save timer

    # Final weights: write .tmp first, then atomic rename.
    out = WEIGHTS / "own-v1.pt"                           # final output file
    tmp = WEIGHTS / "own-v1.pt.tmp"                       # temporary file used while writing
    torch.save({"model": model.state_dict(), "config_name": a.config, "tokenizer_hash": tok_hash}, tmp)
    os.replace(tmp, out)                                  # rename .tmp to the real name (atomic, no broken file)
    print(f"Done: {out}")


if __name__ == "__main__":                                # run main() only when this file is started directly
    main()
