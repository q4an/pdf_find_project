# Imports: standard library first.
import argparse
import math
import os
import time

# PyTorch (the deep learning library) and its functional API (losses, etc.).
import torch
import torch.nn.functional as F

# Project code: model settings, the network, the token data reader, training helpers.
from model.config import get_config
from model.network import Encoder, count_params
from model.data import TokenStream, mlm_mask
from model.train_utils import (
    set_seed, get_rng_state, set_rng_state, get_lr, save_checkpoint,
    load_latest, Logger, file_hash,
)

# Paths and names used for saving files.
TOKENIZER = "model/weights/tokenizer.json"   # tokenizer file (turns text into numbers)
DIR = "model/weights"                        # folder where weights and checkpoints go
PREFIX = "pretrain"                          # file name prefix for checkpoints
LONG_LEN = 512                               # sequence length used in the "long" phase at the end


# Read command line options (for example --lr 0.001). Each add_argument is one option.
def read_args():
    # Create the parser with a short description shown in --help.
    p = argparse.ArgumentParser(description="Stage 1: MLM pretraining")
    # Which model size to use: "base" (big) or "pilot" (small, for quick tests).
    p.add_argument("--config", default="base", choices=["base", "pilot"])
    # Path to the file with the token data.
    p.add_argument("--data", default="model/data_set/tokens.bin")
    # How many tokens to train on in total. This sets the number of steps.
    p.add_argument("--tokens", type=int, default=500_000_000, help="total token target")
    # Sequences per micro-batch (one forward/backward pass).
    p.add_argument("--batch", type=int, default=16)
    # Gradient accumulation: how many micro-batches to add up before one optimizer step.
    # This gives a big effective batch without needing big GPU memory.
    p.add_argument("--accum", type=int, default=16)
    # Sequence length (in tokens) for the normal phase.
    p.add_argument("--length", type=int, default=256)
    # Fraction of steps (at the end) that use the longer 512-token sequences.
    p.add_argument("--long-frac", type=float, default=0.1, help="fraction of steps at length 512 (at the end)")
    # Peak learning rate (how big each weight update is).
    p.add_argument("--lr", type=float, default=3e-4)
    # Number of steps to slowly raise the learning rate at the start (warmup).
    p.add_argument("--warmup", type=int, default=1500)
    # Use float16 mixed precision (faster and less memory on GPU). Only works on CUDA.
    p.add_argument("--fp16", action="store_true")
    # Continue from the latest checkpoint if one exists.
    p.add_argument("--resume", action="store_true")
    # Save a checkpoint every this many minutes.
    p.add_argument("--save-min", type=float, default=15, help="save interval (minutes)")
    # Run N steps only, print the speed, and exit without saving. Used for benchmarking.
    p.add_argument("--speed-test", type=int, default=0, help="run N steps, print speed, exit without saving")
    # Read the options from the command line and return them.
    return p.parse_args()


# Pack everything needed to continue training later into one dictionary.
def make_state(model, opt, scaler, step, lr_mult, config_name, tok_hash, total, long_start):
    return {
        "model": model.state_dict(),          # the network weights
        "opt": opt.state_dict(),              # optimizer memory (AdamW moments)
        "scaler": scaler.state_dict(),        # fp16 loss scale state
        "step": step,                         # which step we are at
        "lr_mult": lr_mult,                   # learning rate multiplier (lowered after NaN recovery)
        "total": total,                       # total number of steps in the schedule
        "long_start": long_start,             # step where the long-sequence phase starts
        "rng": get_rng_state(),               # random number state, so results are repeatable
        "config_name": config_name,           # "base" or "pilot", to check later
        "tokenizer_hash": tok_hash,           # hash of the tokenizer file, to check later
    }


# Put a saved state back into the model, optimizer and scaler.
def restore_state(state, model, opt, scaler):
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    # Older checkpoints may have no scaler data, so only load it if present.
    if state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    set_rng_state(state["rng"])


def main():
    # Read the command line options.
    a = read_args()
    # Get the model settings (layer sizes, vocab size, etc.) for the chosen config.
    cfg = get_config(a.config)
    # Check if a GPU (CUDA) is available. If not, we use the CPU.
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    # fp16 is only used when asked AND a GPU exists.
    fp16 = a.fp16 and cuda

    # Stop early with a clear message if the tokenizer file is missing.
    if not os.path.exists(TOKENIZER):
        raise SystemExit(f"No tokenizer: {TOKENIZER}. Train the tokenizer first.")
    # Hash the tokenizer file. We save this hash so we can detect a changed tokenizer later.
    tok_hash = file_hash(TOKENIZER)
    # Fix the random seed so runs are repeatable.
    set_seed(0)
    # Make sure the output folder exists.
    os.makedirs(DIR, exist_ok=True)

    # Build the network and move it to the GPU or CPU.
    model = Encoder(cfg)
    # Gradient checkpointing: do not keep all intermediate values; recompute them during backward.
    # This uses less memory but is a bit slower.
    model.use_checkpoint = True
    model.to(device)
    print(f"params: {count_params(model):,}  device: {device}  fp16: {fp16}")

    # AdamW optimizer: updates the weights. weight_decay slowly shrinks weights to avoid overfitting.
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    # GradScaler: scales the loss up so small fp16 gradients do not become zero. Disabled when fp16 is off.
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    # Reader that gives batches of token ids from the data file.
    stream = TokenStream(a.data, seed=0)

    # Number of tokens in one optimizer step, for the normal and for the long phase.
    short_tok = a.batch * a.accum * a.length
    # The long phase uses half the batch and twice the accumulation, so the memory stays similar.
    long_tok = max(1, a.batch // 2) * (a.accum * 2) * LONG_LEN
    if a.speed_test:
        # Speed test: the total number of steps is just the requested number. No long phase.
        total = a.speed_test
        long_start = total
    else:
        # Average tokens per step, mixing the normal and the long phase.
        avg_tok = (1 - a.long_frac) * short_tok + a.long_frac * long_tok
        # Number of steps needed to reach the token target.
        total = max(1, round(a.tokens / avg_tok))
        # The step where the long phase starts (the last long_frac part of training).
        long_start = int(total * (1 - a.long_frac))

    # Starting values for the training loop.
    step = 0               # current step
    lr_mult = 1.0          # learning rate multiplier (changes after NaN recovery)
    nan_count = 0          # how many times we saw a NaN loss
    done_tok = 0           # how many tokens we have processed so far
    last_save = time.time()  # time of the last checkpoint save
    # Speed test writes to its own log file so it does not mix with real training logs.
    log_name = "pretrain_speed.log" if a.speed_test else "pretrain.log"
    logger = Logger(os.path.join(DIR, log_name))

    # Resume from the latest checkpoint if asked (and not in speed test mode).
    if a.resume and not a.speed_test:
        state = load_latest(DIR, PREFIX)
        if state is None:
            print("No checkpoint, starting from scratch.")
        else:
            # Refuse to resume if the config or tokenizer is different. The weights would not match.
            if state["config_name"] != a.config or state["tokenizer_hash"] != tok_hash:
                raise SystemExit("Checkpoint was made with a different config or tokenizer. Not resuming.")
            # Load weights, optimizer and random state.
            restore_state(state, model, opt, scaler)
            # Take the step and schedule values from the checkpoint.
            step = state["step"]
            lr_mult = state.get("lr_mult", 1.0)
            total = state.get("total", total)
            long_start = state.get("long_start", long_start)
            print(f"Resuming: step {step}, schedule total {total}, long phase {long_start}")

    # Save a first checkpoint before training, so there is always something to go back to.
    if not a.speed_test:
        save_checkpoint(DIR, PREFIX, make_state(model, opt, scaler, step, lr_mult, a.config, tok_hash, total, long_start))

    # Remember the start step and time, to measure speed later.
    start_step = step
    t0 = time.time()
    # Main training loop: one iteration is one optimizer step.
    while step < total:
        # Are we in the long phase now? If yes, use longer sequences and a smaller batch.
        long = step >= long_start
        seq = LONG_LEN if long else a.length
        bs = max(1, a.batch // 2) if long else a.batch
        acc = a.accum * 2 if long else a.accum

        # Compute the learning rate for this step (warmup, then decay) and apply the multiplier.
        lr = get_lr(step, total, a.warmup, a.lr) * lr_mult
        # Put the new learning rate into the optimizer.
        for g in opt.param_groups:
            g["lr"] = lr

        # Clear the old gradients before we add up the new ones.
        opt.zero_grad(set_to_none=True)
        # Running sum of the loss over the micro-batches (only for logging).
        loss_sum = 0.0
        # Gradient accumulation: run "acc" small batches, add their gradients, then update once.
        for micro in range(acc):
            # Get one batch of token ids.
            ids = stream.batch(step, micro, bs, seq)
            # MLM: hide about 15 percent of the tokens. inp is the input with hidden tokens,
            # sel marks which positions were hidden, target holds the real token ids there.
            inp, sel, target = mlm_mask(ids, cfg.vocab)
            # Move the three tensors to the GPU or CPU.
            inp = inp.to(device)
            sel = sel.to(device)
            target = target.to(device)
            # Run the forward pass. Under autocast, most math runs in fp16 when fp16 is on.
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                # Encode the whole input sequence.
                hidden = model(inp)
                # Predict the hidden tokens only (sel picks those positions).
                logits = model.mlm_logits(hidden, sel)
            # Cross entropy: how wrong the predictions are. Divide by acc so the sum of
            # all micro-batches gives the average loss.
            loss = F.cross_entropy(logits.float(), target) / acc
            # Backward pass: compute gradients. The scaler multiplies the loss first (see GradScaler above).
            scaler.scale(loss).backward()
            # .item() turns the tensor into a plain Python number.
            loss_sum += loss.item()

        # NaN recovery: if the loss is NaN or inf, the training went bad.
        if not math.isfinite(loss_sum):
            nan_count += 1
            print(f"WARNING: step {step} loss NaN ({nan_count} so far)")
            # Load the last good checkpoint.
            state = load_latest(DIR, PREFIX)
            # Stop if NaN happens too many times, or if there is no checkpoint to go back to.
            if nan_count > 3 or state is None:
                raise SystemExit("NaN loss could not be recovered. Stopped.")
            # Go back to the checkpoint and halve the learning rate, so the next try is more careful.
            restore_state(state, model, opt, scaler)
            step = state["step"]
            lr_mult *= 0.5
            print(f"Back to last checkpoint: step {step}, lr mult {lr_mult}")
            # Skip the rest of this loop and start again from the restored step.
            continue

        # Undo the loss scale on the gradients before clipping (the scaler needs this order).
        scaler.unscale_(opt)
        # Gradient clipping: if the total gradient size is above 1.0, shrink it. This keeps updates stable.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # Apply the optimizer update. The scaler skips it if the gradients have inf or NaN.
        scaler.step(opt)
        # Update the loss scale for the next step.
        scaler.update()
        # One step is done. Count it and the tokens it used.
        step += 1
        done_tok += bs * acc * seq

        # Every 100 steps (and at the end), print and log the progress.
        if step % 100 == 0 or step == total:
            # Time since start (never zero, to avoid dividing by zero).
            elapsed = max(time.time() - t0, 1e-9)
            # Steps per second and tokens per second so far.
            step_rate = (step - start_step) / elapsed
            tok_s = done_tok / elapsed
            # Estimated seconds left, based on the current step rate.
            left_s = (total - step) / max(step_rate, 1e-9)
            logger.log(step, loss_sum, tok_s, left_s, lr=lr, long=int(long))

        # Save a checkpoint every save_min minutes (not in speed test mode).
        if not a.speed_test and time.time() - last_save >= a.save_min * 60:
            save_checkpoint(DIR, PREFIX, make_state(model, opt, scaler, step, lr_mult, a.config, tok_hash, total, long_start))
            last_save = time.time()
            print(f"Checkpoint saved: step {step}")

    # Speed test: print the results and stop here. Nothing is saved.
    if a.speed_test:
        # GPU work runs in the background. Wait for it to finish so the timing is correct.
        if cuda:
            torch.cuda.synchronize()
        elapsed = max(time.time() - t0, 1e-9)
        print(f"SPEED: {done_tok / elapsed:,.0f} tok/s, {step} steps, {elapsed:.1f} s")
        # Show the most GPU memory used during the test.
        if cuda:
            print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
        return

    # Training finished: save a final checkpoint.
    save_checkpoint(DIR, PREFIX, make_state(model, opt, scaler, step, lr_mult, a.config, tok_hash, total, long_start))

    # Save only the weights as the final "pretrained.pt" file (used by finetune.py).
    # Write to a .tmp file first, then rename it. This way a crash never leaves a broken file.
    path = os.path.join(DIR, "pretrained.pt")
    torch.save({"model": model.state_dict(), "config_name": a.config, "tokenizer_hash": tok_hash}, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"Done. Weights: {path}")


# Run main() only when this file is started directly (python model/pretrain.py).
if __name__ == "__main__":
    main()
