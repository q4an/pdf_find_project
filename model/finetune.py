# Imports: standard library first.
import argparse
import math
import os
import sys
import time
from pathlib import Path

# PyTorch (the deep learning library) and its functional API (losses, etc.).
import torch
import torch.nn.functional as F

# Project code: model settings, pair data reader, the network, training helpers.
from model.config import get_config
from model.data import PairData
from model.network import Encoder
from model.train_utils import (Logger, file_hash, save_checkpoint, get_lr, get_rng_state, set_rng_state,
                               load_latest, set_seed)

# Paths. Path(__file__) is this file, so the paths work no matter where you run from.
WEIGHTS = Path(__file__).resolve().parent / "weights"   # folder for weights
CKPT = WEIGHTS / "ckpt"                                 # folder for checkpoints
TOKENIZER = WEIGHTS / "tokenizer.json"                  # tokenizer file (turns text into numbers)
PREFIX = "finetune"                                     # file name prefix for checkpoints


# Read command line options (for example --steps 1000). Each add_argument is one option.
def read_args():
    # Create the parser with a short description shown in --help.
    p = argparse.ArgumentParser(description="Stage 2: InfoNCE pair training")
    # Which model size to use: "base" (big) or "pilot" (small, for quick tests).
    p.add_argument("--config", default="base", choices=["base", "pilot"])
    # The pretrained weights file from pretrain.py. This is the starting point.
    p.add_argument("--pretrained", default=str(WEIGHTS / "pretrained.pt"))
    # One or more jsonl files with pairs of texts that belong together.
    p.add_argument("--pairs", nargs="+", required=True, help="pair jsonl files")
    # Number of pairs in one batch. In InfoNCE, the other pairs in the batch act as wrong answers.
    p.add_argument("--batch", type=int, default=64)
    # Maximum length (in tokens) of each text.
    p.add_argument("--length", type=int, default=256,
                   help="PDF chunks are long, inference uses 512; lower this if memory is not enough")
    # Total number of training steps.
    p.add_argument("--steps", type=int, default=3000)
    # Peak learning rate. It is smaller than pretraining, because we only adjust the model a little.
    p.add_argument("--lr", type=float, default=2e-5)
    # Number of steps to slowly raise the learning rate at the start (warmup).
    p.add_argument("--warmup", type=int, default=100)
    # Temperature for the similarity scores. Smaller values make the model more strict about the best match.
    p.add_argument("--temperature", type=float, default=0.05)
    # Use float16 mixed precision (faster and less memory on GPU). Only works on CUDA.
    p.add_argument("--fp16", action="store_true")
    # Continue from the latest checkpoint if one exists.
    p.add_argument("--resume", action="store_true")
    # Save a checkpoint every this many minutes.
    p.add_argument("--save-min", type=float, default=15)
    # Read the options from the command line and return them.
    return p.parse_args()


# Pack everything needed to continue training later into one dictionary.
def make_state(step, model, opt, scaler, config_name, tok_hash):
    return {
        "model": model.state_dict(),          # the network weights
        "opt": opt.state_dict(),              # optimizer memory (AdamW moments)
        "scaler": scaler.state_dict(),        # fp16 loss scale state
        "step": step,                         # which step we are at
        "rng": get_rng_state(),               # random number state, so results are repeatable
        "config_name": config_name,           # "base" or "pilot", to check later
        "tokenizer_hash": tok_hash,           # hash of the tokenizer file, to check later
    }


def main():
    # Read the command line options.
    a = read_args()
    # Use the GPU (CUDA) if there is one, otherwise the CPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # fp16 is only used when asked AND a GPU exists.
    fp16 = a.fp16 and device == "cuda"
    # Fix the random seed so runs are repeatable.
    set_seed(0)

    # Load the pretrained file from stage 1. map_location="cpu" loads it on the CPU first, to be safe.
    pre = torch.load(a.pretrained, map_location="cpu", weights_only=False)
    # The pretrained model must use the same config (size) as we want now.
    if pre["config_name"] != a.config:
        sys.exit(f"Config mismatch: pretraining {pre['config_name']}, requested {a.config}")
    # The tokenizer must be the same one used for pretraining. Otherwise the token ids mean different things.
    tok_hash = file_hash(str(TOKENIZER))
    if pre["tokenizer_hash"] != tok_hash:
        sys.exit("Tokenizer changed: pretraining and tokenizer.json do not match.")

    # Build the network, move it to the GPU or CPU, and load the pretrained weights.
    model = Encoder(get_config(a.config)).to(device)
    model.load_state_dict(pre["model"])
    # Gradient checkpointing: save memory by recomputing some values during backward. Slower but smaller.
    model.use_checkpoint = True
    # AdamW optimizer: updates the weights. weight_decay slowly shrinks weights to avoid overfitting.
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    # GradScaler: scales the loss up so small fp16 gradients do not become zero. Disabled when fp16 is off.
    scaler = torch.amp.GradScaler(device, enabled=fp16)
    # Reader that gives batches of text pairs (already turned into token ids).
    data = PairData(a.pairs, tokenizer_path=str(TOKENIZER), max_len=a.length)

    # Where training starts. 0 means from the beginning.
    start = 0
    # Resume from the latest checkpoint if asked.
    if a.resume:
        state = load_latest(CKPT, PREFIX)
        if state is not None:
            # Refuse to resume if the config or tokenizer is different.
            if state["config_name"] != a.config or state["tokenizer_hash"] != tok_hash:
                sys.exit("Checkpoint was made with a different config or tokenizer. Not resuming.")
            # Load weights, optimizer, scaler and random state.
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            # Older checkpoints may have no scaler data, so only load it if present.
            if state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            set_rng_state(state["rng"])
            # Continue from the step after the saved one.
            start = state["step"] + 1
            print(f"Resuming from step {start}")

    # Logger writes the training log. Timers are used for speed and time-left estimates.
    logger = Logger(WEIGHTS / "finetune.log")
    last_save = time.time()     # time of the last checkpoint save
    t0 = time.time()            # start time, for speed measurement
    count = 0                   # number of steps run in this session (for average speed)
    # Turn on training mode (for example, dropout is active).
    model.train()
    # Main training loop: one iteration is one optimizer step.
    for step in range(start, a.steps):
        # Get a batch: token ids and the "real token" masks for text A and text B.
        ids_a, real_a, ids_b, real_b = data.batch(step, a.batch)
        # Move all four tensors to the GPU or CPU.
        ids_a, real_a = ids_a.to(device), real_a.to(device)
        ids_b, real_b = ids_b.to(device), real_b.to(device)

        # Compute the learning rate for this step (warmup, then decay) and put it in the optimizer.
        lr = get_lr(step, a.steps, a.warmup, a.lr)
        for group in opt.param_groups:
            group["lr"] = lr

        # Encode both texts of every pair into one vector each. Under autocast, math may run in fp16.
        with torch.autocast(device, dtype=torch.float16, enabled=fp16):
            ea = model.embed(ids_a, real_a)
            eb = model.embed(ids_b, real_b)
        # Similarity matrix: score[i, j] = how similar text A of pair i is to text B of pair j.
        # Dividing by the temperature makes the scores sharper.
        scores = (ea.float() @ eb.float().T) / a.temperature
        # Labels: for row i, the correct answer is column i (the matching pair). So the labels are 0, 1, 2, ...
        y = torch.arange(scores.size(0), device=device)
        # InfoNCE loss, symmetric: check A to B (rows) and B to A (columns, via .T). Average the two.
        loss = (F.cross_entropy(scores, y) + F.cross_entropy(scores.T, y)) / 2

        # Turn the loss into a plain number to check it.
        loss_val = loss.item()
        # If the loss is NaN or inf, stop with a hint. Resume from the checkpoint with a lower lr.
        if not math.isfinite(loss_val):
            sys.exit(f"Step {step}: loss NaN. Use --resume to go back to the last checkpoint and lower lr.")

        # Clear the old gradients, then compute new gradients (the scaler multiplies the loss first).
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        # Undo the loss scale before clipping (the scaler needs this order).
        scaler.unscale_(opt)
        # Gradient clipping: if the total gradient size is above 1.0, shrink it. This keeps updates stable.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # Apply the optimizer update, then update the loss scale for the next step.
        scaler.step(opt)
        scaler.update()

        # Count this step. Every 100 steps (and the last one), write the log.
        count += 1
        if step % 100 == 0 or step == a.steps - 1:
            # Average time per step so far, used for the speed and time-left numbers.
            elapsed = time.time() - t0
            sec_step = elapsed / count
            # Tokens per second: 2 texts per pair, batch pairs, length tokens each.
            tok_s = 2 * a.batch * a.length / sec_step
            # Last argument is the estimated time left (in seconds).
            logger.log(step, loss_val, tok_s, (a.steps - step - 1) * sec_step, lr=lr)

        # Save a checkpoint every save_min minutes.
        if time.time() - last_save > a.save_min * 60:
            save_checkpoint(CKPT, PREFIX, make_state(step, model, opt, scaler, a.config, tok_hash))
            last_save = time.time()

    # Training is done. Save only the weights as "own-v1.pt" (the final model).
    # Write to a .tmp file first, then rename it. This way a crash never leaves a broken file.
    out = WEIGHTS / "own-v1.pt"
    tmp = WEIGHTS / "own-v1.pt.tmp"
    torch.save({"model": model.state_dict(), "config_name": a.config, "tokenizer_hash": tok_hash}, tmp)
    os.replace(tmp, out)
    print(f"Done: {out}")


# Run main() only when this file is started directly (python model/finetune.py).
if __name__ == "__main__":
    main()
