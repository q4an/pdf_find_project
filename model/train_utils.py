import glob
import hashlib
import math
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(d):
    random.setstate(d["python"])
    np.random.set_state(d["numpy"])
    torch.set_rng_state(d["torch"])
    if torch.cuda.is_available() and d.get("cuda") is not None:
        torch.cuda.set_rng_state_all(d["cuda"])


def get_lr(step, total_steps, warmup, max_lr, min_ratio=0.1):
    if warmup > 0 and step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def save_checkpoint(folder, prefix, state, keep=3):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{prefix}_{state['step']:08d}.pt")
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)

    files = sorted(glob.glob(os.path.join(glob.escape(folder), f"{glob.escape(prefix)}_*.pt")))
    for old in files[:max(0, len(files) - keep)]:
        os.remove(old)
    return path


def load_latest(folder, prefix):
    files = sorted(glob.glob(os.path.join(glob.escape(folder), f"{glob.escape(prefix)}_*.pt")))
    if not files:
        return None
    return torch.load(files[-1], map_location="cpu", weights_only=False)


class Logger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step, loss, tok_s, left_s, **extra):
        line = f"step {step} | loss {loss:.4f} | {tok_s:.0f} tok/s | left {left_s / 60:.0f} min"
        for key, value in extra.items():
            line += f" | {key} {value}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
