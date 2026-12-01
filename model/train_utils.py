"""Training helpers: seed, learning rate, checkpoints, logger.
Not run on its own; pretrain.py and finetune.py import it.
Example: from model.train_utils import save_checkpoint, load_latest, Logger
"""
# Standard Python tools (built in, no install needed).
import glob
import hashlib
import math
import os
import random
from pathlib import Path

# Third-party: numpy for number arrays, torch for deep learning.
import numpy as np
import torch


def set_seed(seed):
    # Fix the random number generators, so the same seed gives the same results (repeatable runs).
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_rng_state():
    # Save the current state of every random generator (so a resumed run continues the same sequence).
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        # GPU random state only exists if a GPU is available; otherwise None.
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(d):
    # Restore the random states saved by get_rng_state (used when resuming).
    random.setstate(d["python"])
    np.random.set_state(d["numpy"])
    torch.set_rng_state(d["torch"])
    # Restore GPU state only if a GPU is here and the saved state has one.
    if torch.cuda.is_available() and d.get("cuda") is not None:
        torch.cuda.set_rng_state_all(d["cuda"])


def get_lr(step, total_steps, warmup, max_lr, min_ratio=0.1):
    # First linear warmup, then cosine decay (down to min_ratio * max_lr).
    # Learning rate = how big each training step is. Start small, then go up, then down slowly.
    # Still in warmup: rise in a straight line from near 0 up to max_lr. (+1 avoids 0 at step 0.)
    if warmup > 0 and step < warmup:
        return max_lr * (step + 1) / warmup
    # progress: 0 at the end of warmup, 1 at the last step.
    progress = (step - warmup) / max(1, total_steps - warmup)
    # Keep progress between 0 and 1 (in case step goes past the end).
    progress = min(1.0, max(0.0, progress))
    # Cosine: 0.5 * (1 + cos) goes smoothly from 1 down to 0. So lr goes from max_lr down to min_ratio * max_lr.
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def save_checkpoint(folder, prefix, state, keep=3):
    # Write to a .tmp file first, then rename with os.replace (atomic).
    # Make the folder if it does not exist yet.
    os.makedirs(folder, exist_ok=True)
    # File name like pretrain_00001000.pt. 8 digits, so names sort in step order.
    path = os.path.join(folder, f"{prefix}_{state['step']:08d}.pt")
    # Save to a temp name first. If the program crashes mid-save, the real file is not broken.
    tmp = path + ".tmp"
    torch.save(state, tmp)
    # Rename the temp file to the real name. This is one step, so the file is either old or fully new.
    os.replace(tmp, path)

    # Keep only the last `keep` checkpoints.
    # glob.escape: protects folder/prefix names with special characters like [ or *.
    files = sorted(glob.glob(os.path.join(glob.escape(folder), f"{glob.escape(prefix)}_*.pt")))
    # Delete the oldest files, so only the newest `keep` remain.
    for old in files[:max(0, len(files) - keep)]:
        os.remove(old)
    # Return the path of the file just saved.
    return path


def load_latest(folder, prefix):
    # Find all checkpoints with this prefix. Sorted by name, so the last one is the newest.
    files = sorted(glob.glob(os.path.join(glob.escape(folder), f"{glob.escape(prefix)}_*.pt")))
    # Nothing saved yet: return None.
    if not files:
        return None
    # Load the newest one. map_location="cpu": works even without a GPU.
    # weights_only=False: allow the full saved data (dicts, RNG states, etc.).
    return torch.load(files[-1], map_location="cpu", weights_only=False)


class Logger:
    # Writes progress lines to the screen and to a log file.
    def __init__(self, path):
        # Turn the path into a Path object (easier to use).
        self.path = Path(path)
        # Create the log folder if missing.
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step, loss, tok_s, left_s, **extra):
        # One line of text: step, loss (4 decimals), speed in tokens/second, minutes left.
        line = f"step {step} | loss {loss:.4f} | {tok_s:.0f} tok/s | left {left_s / 60:.0f} min"
        # Add any extra values at the end, like " | acc 0.91".
        for key, value in extra.items():
            line += f" | {key} {value}"
        # Print now. flush=True: show it right away, do not wait in a buffer.
        print(line, flush=True)
        # Also add the same line to the end of the log file. utf-8 for Turkish letters.
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def file_hash(path):
    # sha256 of the file (used to check the tokenizer).
    # A hash is a short fingerprint. If the file changes, the fingerprint changes.
    h = hashlib.sha256()
    # Open in binary mode (raw bytes, not text).
    with open(path, "rb") as f:
        # Read in 1 MB pieces, so a big file does not fill memory. Stop when read gives empty bytes (end of file).
        for chunk in iter(lambda: f.read(1 << 20), b""):
            # Add this piece to the hash.
            h.update(chunk)
    # Return the hash as hex text (letters and digits).
    return h.hexdigest()
