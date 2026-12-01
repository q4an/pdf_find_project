import glob
import hashlib
import math
import os
import random
from pathlib import Path

import numpy as np
import torch


# Set all random seeds, so runs can be repeated with the same results.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Save the current state of all random number generators (for resuming training).
def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        # GPU random state, only if a GPU is available.
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


# Put back the random number generator states saved by get_rng_state().
def set_rng_state(d):
    random.setstate(d["python"])
    np.random.set_state(d["numpy"])
    torch.set_rng_state(d["torch"])
    # Restore GPU state only if a GPU is there and the state was saved.
    if torch.cuda.is_available() and d.get("cuda") is not None:
        torch.cuda.set_rng_state_all(d["cuda"])


# Learning rate for the current step.
def get_lr(step, total_steps, warmup, max_lr, min_ratio=0.1):
    # Warmup: during the first steps, raise the learning rate slowly up to max_lr.
    if warmup > 0 and step < warmup:
        return max_lr * (step + 1) / warmup
    # After warmup: how far we are through training, from 0.0 to 1.0.
    progress = (step - warmup) / max(1, total_steps - warmup)
    # Keep progress between 0 and 1.
    progress = min(1.0, max(0.0, progress))
    # Cosine decay: the rate smoothly goes down from max_lr to min_ratio * max_lr.
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


# Save a checkpoint file safely, then delete old ones.
def save_checkpoint(folder, prefix, state, keep=3):
    # Make the folder if it does not exist yet.
    os.makedirs(folder, exist_ok=True)
    # File name looks like prefix_00001234.pt (step number, 8 digits).
    path = os.path.join(folder, f"{prefix}_{state['step']:08d}.pt")
    # Write to a temp file first. If the program crashes mid-write, the real file is not damaged.
    tmp = path + ".tmp"
    torch.save(state, tmp)
    # Atomic rename: the real file appears only once it is completely written.
    os.replace(tmp, path)

    # Find all checkpoints with this prefix, sorted from oldest to newest.
    files = sorted(glob.glob(os.path.join(glob.escape(folder), f"{glob.escape(prefix)}_*.pt")))
    # Delete the oldest ones so only the newest "keep" files remain.
    for old in files[:max(0, len(files) - keep)]:
        os.remove(old)
    return path


# Load the newest checkpoint, or return None if there is none.
def load_latest(folder, prefix):
    # Same search as above. Sorted by name, so the last one is the newest.
    files = sorted(glob.glob(os.path.join(glob.escape(folder), f"{glob.escape(prefix)}_*.pt")))
    if not files:
        return None
    # Load on CPU so it works without a GPU.
    return torch.load(files[-1], map_location="cpu", weights_only=False)


# Writes training progress lines to the screen and to a log file.
class Logger:
    def __init__(self, path):
        # Turn the path into a Path object.
        self.path = Path(path)
        # Make the log's folder if it does not exist.
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step, loss, tok_s, left_s, **extra):
        # Main line: step, loss, speed (tokens per second), and minutes left.
        line = f"step {step} | loss {loss:.4f} | {tok_s:.0f} tok/s | left {left_s / 60:.0f} min"
        # Add any extra values given as keyword arguments, one after another.
        for key, value in extra.items():
            line += f" | {key} {value}"
        # Show it on screen right away.
        print(line, flush=True)
        # Also add it to the end of the log file.
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# Compute a SHA-256 fingerprint of a file, reading it in 1 MB pieces to save memory.
def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        # Read 1 MB at a time until the end of the file (empty bytes).
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    # Return the fingerprint as a hex string.
    return h.hexdigest()
