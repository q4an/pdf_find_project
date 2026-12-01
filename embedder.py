"""Our own text-to-vector model: turns text into a 512-number, unit-length vector.

index.py and search.py only use NAME, embed_passages and embed_query.
Required files: model/weights/tokenizer.json and model/weights/own-v1.pt (training must run first).
Contract: embed_passages(texts) -> (n, 512) float32, rows L2 normalized;
embed_query(text) -> (512,). If NAME changes, index.py re-indexes all books.
"""
# Standard library tools.
import contextlib  # "do nothing" context, used on CPU
import os  # file paths

import numpy as np  # arrays of numbers

from model.config import PAD  # id of the padding token (0)

# Name of this model version. Changing it means all books get indexed again.
NAME = "own-v1"

# Folder with the model files: model/weights/, next to this file.
DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "weights")
TOKENIZER_PATH = os.path.join(DIR, "tokenizer.json")  # tokenizer file
WEIGHTS_PATH = os.path.join(DIR, "own-v1.pt")  # trained weights file
# Batch size for embedding: how many texts are processed at once.
GROUP = 32  # how many texts are processed at once

# Remember the loaded model after the first call, so it is loaded only once.
_loaded = None  # (tokenizer, net, device, cfg); filled once, on first use


def _load():
    global _loaded  # we will change this module-level variable
    # Already loaded: reuse it.
    if _loaded is not None:
        return _loaded

    # Check that both files exist before we try to load anything.
    for path in (WEIGHTS_PATH, TOKENIZER_PATH):
        if not os.path.exists(path):
            # Stop with a helpful message if a file is missing.
            raise FileNotFoundError(
                f"File missing: {path}. Training must run first "
                "(model/pretrain.py and model/finetune.py).")

    # Heavy libraries are loaded only when first needed. This keeps importing this file fast.
    import torch
    from tokenizers import Tokenizer
    from model.config import get_config
    from model.network import Encoder
    from model.train_utils import file_hash

    # Load the saved training file. It holds the weights and some settings.
    # map_location="cpu": load to CPU first. weights_only=False: the file also holds settings, not only numbers.
    ck = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)
    # Make sure the tokenizer file is the same one used in training.
    # Otherwise the same ids would mean different words.
    if ck.get("tokenizer_hash") and ck["tokenizer_hash"] != file_hash(TOKENIZER_PATH):
        raise RuntimeError("tokenizer.json is not the same as the tokenizer the model was trained with.")

    # Settings (model size etc.) that were saved with the weights.
    cfg = get_config(ck["config_name"])
    net = Encoder(cfg)  # build an empty model with those settings
    net.load_state_dict(ck["model"])  # put the trained numbers into it

    # Use the GPU if there is one, otherwise the CPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Move the model to the device. eval() turns off training-only parts like dropout.
    net.to(device).eval()

    tok = Tokenizer.from_file(TOKENIZER_PATH)  # load the tokenizer
    tok.enable_truncation(max_length=cfg.max_len)  # long text: cut it, keeping the final [SEP]

    # Save everything, so the next call can reuse it.
    _loaded = (tok, net, device, cfg)
    return _loaded


def _embed_all(texts):
    import torch  # load torch only when embedding

    # Get the model parts. The first call loads them.
    tok, net, device, cfg = _load()
    # Empty result table: one row per text, cfg.dim numbers per row (512).
    out = np.zeros((len(texts), cfg.dim), dtype=np.float32)

    # Sort by length so short texts go together, then put them back in the original order.
    # Why: texts of similar length need less padding, so each batch is faster.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))

    # float16 on GPU (for speed on a 4 GB card); normal float32 on CPU.
    if device == "cuda":
        mixed = torch.autocast("cuda", dtype=torch.float16)
    else:
        mixed = contextlib.nullcontext()  # on CPU: do nothing special

    # no_grad: we only need the results, not the training info. "mixed": float16 on GPU.
    with torch.no_grad(), mixed:
        # Go through the sorted texts in groups of GROUP (32).
        for start in range(0, len(order), GROUP):
            # Original positions of this group's texts.
            idx = order[start:start + GROUP]
            # Turn these texts into token ids. Long ones are cut to max_len.
            encs = tok.encode_batch([texts[i] for i in idx])
            # Length of the longest text in this group.
            n = max(len(k.ids) for k in encs)

            # Table full of PAD (0), one row per text.
            ids = torch.full((len(idx), n), PAD, dtype=torch.long)
            # Copy each text's ids into its row.
            for j, k in enumerate(encs):
                ids[j, :len(k.ids)] = torch.tensor(k.ids, dtype=torch.long)
            # True for real tokens, False for padding. The model ignores padding.
            real = ids != PAD

            v = net.embed(ids.to(device), real.to(device))  # L2 normalized (Encoder.pool)
            # Move the vectors to CPU as numpy and put them back at their original positions.
            out[idx] = v.float().cpu().numpy()

    # All vectors, in the original order of the input.
    return out


# Turn many texts into vectors. Returns a table of shape (n, 512).
def embed_passages(texts):
    return _embed_all(list(texts))


# Turn one text into one vector (512 numbers).
def embed_query(text):
    # _embed_all returns a table with one row. Take that row.
    return _embed_all([text])[0]
