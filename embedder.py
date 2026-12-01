import contextlib
import os

import numpy as np

from model.config import PAD

NAME = "own-v1"

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "weights")
TOKENIZER_PATH = os.path.join(DIR, "tokenizer.json")
WEIGHTS_PATH = os.path.join(DIR, "own-v1.pt")
GROUP = 32

_loaded = None


def _load():
    global _loaded
    if _loaded is not None:
        return _loaded

    for path in (WEIGHTS_PATH, TOKENIZER_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"File missing: {path}. Training must run first "
                "(model/pretrain.py and model/finetune.py).")

    import torch
    from tokenizers import Tokenizer
    from model.config import get_config
    from model.network import Encoder
    from model.train_utils import file_hash

    ck = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)
    if ck.get("tokenizer_hash") and ck["tokenizer_hash"] != file_hash(TOKENIZER_PATH):
        raise RuntimeError("tokenizer.json is not the same as the tokenizer the model was trained with.")

    cfg = get_config(ck["config_name"])
    net = Encoder(cfg)
    net.load_state_dict(ck["model"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net.to(device).eval()

    tok = Tokenizer.from_file(TOKENIZER_PATH)
    tok.enable_truncation(max_length=cfg.max_len)

    _loaded = (tok, net, device, cfg)
    return _loaded


def _embed_all(texts):
    import torch

    tok, net, device, cfg = _load()
    out = np.zeros((len(texts), cfg.dim), dtype=np.float32)

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))

    if device == "cuda":
        mixed = torch.autocast("cuda", dtype=torch.float16)
    else:
        mixed = contextlib.nullcontext()

    with torch.no_grad(), mixed:
        for start in range(0, len(order), GROUP):
            idx = order[start:start + GROUP]
            encs = tok.encode_batch([texts[i] for i in idx])
            n = max(len(k.ids) for k in encs)

            ids = torch.full((len(idx), n), PAD, dtype=torch.long)
            for j, k in enumerate(encs):
                ids[j, :len(k.ids)] = torch.tensor(k.ids, dtype=torch.long)
            real = ids != PAD

            v = net.embed(ids.to(device), real.to(device))
            out[idx] = v.float().cpu().numpy()

    return out


def embed_passages(texts):
    return _embed_all(list(texts))


def embed_query(text):
    return _embed_all([text])[0]
