from dataclasses import dataclass


@dataclass
class Config:
    vocab: int = 16000
    dim: int = 512
    layers: int = 12
    heads: int = 8
    hidden: int = 2048
    max_len: int = 512
    dropout: float = 0.0


BASE = Config()
PILOT = Config(dim=256, layers=6, heads=4, hidden=1024)


def get_config(name):
    return {"base": BASE, "pilot": PILOT}[name]


PAD = 0
UNK = 1
CLS = 2
SEP = 3
MASK = 4
