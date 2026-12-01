"""Model size settings and special token ids.
Usage: from model.config import get_config, PAD, UNK, CLS, SEP, MASK
BASE is about 46M parameters, PILOT about 10M (for small tests).
"""
# dataclass: a shortcut that writes the __init__ for a class that only stores values.
from dataclasses import dataclass


@dataclass
# One set of model size settings. The = values are defaults.
class Config:
    # Number of different tokens (word pieces) the model knows.
    vocab: int = 16000
    # Size of each token vector.
    dim: int = 512
    # How many transformer blocks are stacked.
    layers: int = 12
    # How many attention heads. dim must divide evenly by heads (512 / 8 = 64 each).
    heads: int = 8
    # Inner size of the feed-forward part (4 times dim is common).
    hidden: int = 2048
    # Longest text in pieces. Also the size of the position table.
    max_len: int = 512
    # Dropout chance. 0.0 = off.
    dropout: float = 0.0


BASE = Config()                                          # ~46M parameters
PILOT = Config(dim=256, layers=6, heads=4, hidden=1024)  # ~10M parameters


def get_config(name):
    # Pick a size by name: "base" or "pilot". Wrong name gives a KeyError.
    return {"base": BASE, "pilot": PILOT}[name]


# Same special ids as the tokenizer
# Special token ids. They must match the numbers in model/tokenizer.py.
# PAD: filler for short texts (ignored). UNK: unknown word.
PAD = 0
UNK = 1
# CLS: marker at the start of a text. SEP: marker at the end.
CLS = 2
SEP = 3
# MASK: a hidden piece, used in masked-word training.
MASK = 4
