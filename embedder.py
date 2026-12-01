import contextlib  # tools for "do nothing" context blocks
import os  # file path helpers

import numpy as np  # fast number arrays

from model.config import PAD  # padding token id

NAME = "own-v1"  # name of this model version

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "weights")  # folder with the model files
TOKENIZER_PATH = os.path.join(DIR, "tokenizer.json")  # tokenizer file
WEIGHTS_PATH = os.path.join(DIR, "own-v1.pt")  # trained model weights file
GROUP = 32  # how many texts are processed together in one batch

_loaded = None  # keeps the model after the first load, so it is loaded only once


def _load():  # load the tokenizer and model, only the first time
    global _loaded  # we change the value saved above
    if _loaded is not None:  # already loaded
        return _loaded  # reuse it

    for path in (WEIGHTS_PATH, TOKENIZER_PATH):  # check both files exist
        if not os.path.exists(path):  # a file is missing
            raise FileNotFoundError(  # stop with a clear message
                f"File missing: {path}. Training must run first "
                "(model/pretrain.py and model/finetune.py).")

    import torch  # import here so the file loads without torch
    from tokenizers import Tokenizer  # tokenizer library
    from model.config import get_config  # reads model settings by name
    from model.network import Encoder  # the model itself
    from model.train_utils import file_hash  # computes a file's hash, to check it

    ck = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)  # load the saved checkpoint onto the CPU first
    if ck.get("tokenizer_hash") and ck["tokenizer_hash"] != file_hash(TOKENIZER_PATH):  # tokenizer must match the one used in training
        raise RuntimeError("tokenizer.json is not the same as the tokenizer the model was trained with.")  # stop if it differs

    cfg = get_config(ck["config_name"])  # get the model settings saved with the checkpoint
    net = Encoder(cfg)  # build an empty model with those settings
    net.load_state_dict(ck["model"])  # fill it with the trained numbers

    device = "cuda" if torch.cuda.is_available() else "cpu"  # use the GPU if there is one, else the CPU
    net.to(device).eval()  # move the model to that device and set evaluation mode (no training)

    tok = Tokenizer.from_file(TOKENIZER_PATH)  # load the tokenizer
    tok.enable_truncation(max_length=cfg.max_len)  # cut any text longer than the model can take

    _loaded = (tok, net, device, cfg)  # save everything for next time
    return _loaded  # give it back


def _embed_all(texts):  # turn a list of texts into a list of vectors
    import torch  # import here so the file loads without torch

    tok, net, device, cfg = _load()  # get the model, tokenizer and settings
    out = np.zeros((len(texts), cfg.dim), dtype=np.float32)  # empty result: one row per text, cfg.dim numbers each

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # order of texts from shortest to longest
    # short texts are batched together, so less padding is needed per batch and it runs faster

    if device == "cuda":  # running on GPU
        mixed = torch.autocast("cuda", dtype=torch.float16)  # use 16-bit numbers to go faster
    else:  # running on CPU
        mixed = contextlib.nullcontext()  # do nothing extra

    with torch.no_grad(), mixed:  # no gradients needed for inference (saves memory)
        for start in range(0, len(order), GROUP):  # go through the sorted texts, GROUP at a time
            idx = order[start:start + GROUP]  # original positions of this group's texts
            encs = tok.encode_batch([texts[i] for i in idx])  # turn this group's texts into token ids
            n = max(len(k.ids) for k in encs)  # length of the longest text in this group

            ids = torch.full((len(idx), n), PAD, dtype=torch.long)  # table filled with PAD (padding)
            for j, k in enumerate(encs):  # fill each row
                ids[j, :len(k.ids)] = torch.tensor(k.ids, dtype=torch.long)  # real tokens go at the start of the row
            real = ids != PAD  # True for real tokens, False for padding

            v = net.embed(ids.to(device), real.to(device))  # run the model to get one vector per text
            out[idx] = v.float().cpu().numpy()  # copy the vectors back to their original positions

    return out  # all vectors, in the original order


def embed_passages(texts):  # vectors for a list of long texts (documents)
    return _embed_all(list(texts))  # make a list and embed it


def embed_query(text):  # vector for one short text (a search query)
    return _embed_all([text])[0]  # embed it as a list of one and take the first vector
