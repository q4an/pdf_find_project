from dataclasses import dataclass


# A dataclass is a simple class that just holds settings.
@dataclass
class Config:
    # Model size settings. Each field is one setting.
    vocab: int = 16000        # how many different tokens the model knows
    dim: int = 512            # size of each token's vector (width of the model)
    layers: int = 12          # how many transformer blocks are stacked
    heads: int = 8            # how many attention heads run in parallel
    hidden: int = 2048        # size of the middle layer of each block's feed-forward part
    max_len: int = 512        # longest input (in tokens) the model accepts
    dropout: float = 0.0      # chance to randomly turn off values during training (0 = off)


# Full-size model settings.
BASE = Config()
# Smaller model for quick tests. Only the size numbers differ from BASE.
PILOT = Config(dim=256, layers=6, heads=4, hidden=1024)


# Look up a config by its name ("base" or "pilot").
def get_config(name):
    return {"base": BASE, "pilot": PILOT}[name]


# Special token ids. These are fixed numbers in the tokenizer vocab.
PAD = 0     # padding, fills up short inputs
UNK = 1     # unknown word
CLS = 2     # start-of-sequence marker
SEP = 3     # separator / end marker
MASK = 4    # hidden token used during masked-word training
