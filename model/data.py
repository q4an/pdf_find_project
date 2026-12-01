import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from model.config import CLS, MASK, SEP

FILES = {
    "tr": "20231101.tr/train-00000-of-00002.parquet",
    "en": "20231101.en/train-00000-of-00041.parquet",
}
MB = 150


def _line_stream(path, tok, batch=1000):
    with open(path, encoding="utf-8") as f:
        while True:
            raw = list(itertools.islice(f, batch))
            if not raw:
                break
            lines = [s.strip() for s in raw]
            lines = [s for s in lines if s]
            if not lines:
                continue
            for enc in tok.encode_batch(lines, add_special_tokens=False):
                yield enc.ids + [SEP]


def tokenize_files(txt_files, out_bin, tokenizer_path="model/weights/tokenizer.json", ratios=None, max_tokens=None):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_path)
    if ratios is None:
        ratios = [1.0] * len(txt_files)
    if len(ratios) != len(txt_files):
        raise ValueError("ratios and file list must have the same length")

    streams = [_line_stream(path, tok) for path in txt_files]
    counts = [0] * len(streams)
    live = list(range(len(streams)))
    total = 0

    with open(out_bin, "wb") as out:
        while live:
            i = min(live, key=lambda k: counts[k] / ratios[k])
            ids = next(streams[i], None)
            if ids is None:
                live.remove(i)
                continue
            out.write(np.array(ids, dtype=np.uint16).tobytes())
            counts[i] += len(ids)
            total += len(ids)
            if max_tokens is not None and total >= max_tokens:
                break
    return total


class TokenStream:
    def __init__(self, bin_path, seed=0):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.n = len(self.data)
        self.seed = seed

    def batch(self, step, micro, batch_size, length):
        import torch
        rs = np.random.RandomState(self.seed + step * 1000 + micro)
        L = length - 2
        starts = rs.randint(0, self.n - L + 1, size=batch_size)
        x = np.empty((batch_size, length), dtype=np.int64)
        x[:, 0] = CLS
        x[:, -1] = SEP
        for i, b in enumerate(starts):
            x[i, 1:-1] = self.data[b:b + L]
        return torch.from_numpy(x)


def mlm_mask(ids, vocab, ratio=0.15):
    import torch
    ok = ids > MASK
    sel = (torch.rand(ids.shape) < ratio) & ok
    r = torch.rand(ids.shape)
    inp = ids.clone()
    inp[sel & (r < 0.8)] = MASK
    rand_mask = sel & (r >= 0.8) & (r < 0.9)
    inp[rand_mask] = torch.randint(MASK + 1, vocab, (int(rand_mask.sum()),))
    target = ids[sel]
    return inp, sel, target


class PairData:
    def __init__(self, jsonl_paths, tokenizer_path="model/weights/tokenizer.json", max_len=512, seed=0):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(tokenizer_path)
        self.max_len = max_len
        self.seed = seed
        self.records = []
        for path in jsonl_paths:
            with open(path, encoding="utf-8") as f:
                for line_no, line in enumerate(f):
                    if line_no % 20 == 0:
                        continue
                    if line.strip():
                        self.records.append(json.loads(line))

    def __len__(self):
        return len(self.records)

    def _encode(self, texts):
        import torch
        encs = self.tok.encode_batch(texts, add_special_tokens=False)
        seqs = [[CLS] + k.ids[: self.max_len - 2] + [SEP] for k in encs]
        n = max(len(d) for d in seqs)
        ids = np.zeros((len(seqs), n), dtype=np.int64)
        for i, d in enumerate(seqs):
            ids[i, : len(d)] = d
        ids = torch.from_numpy(ids)
        return ids, ids != 0

    def batch(self, step, batch_size):
        rs = np.random.RandomState(self.seed + step)
        picked, groups = [], set()
        for i in rs.permutation(len(self.records)):
            rec = self.records[i]
            if rec["group"] in groups:
                continue
            groups.add(rec["group"])
            picked.append(rec)
            if len(picked) == batch_size:
                break
        if len(picked) < batch_size:
            raise ValueError("Not enough different groups to fill a batch")
        ids_a, real_a = self._encode([k["a"] for k in picked])
        ids_b, real_b = self._encode([k["b"] for k in picked])
        return ids_a, real_a, ids_b, real_b


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    import re

    lang = sys.argv[1] if len(sys.argv) > 1 else ""
    folder = Path(__file__).parent / "data_set"

    if lang == "tokenize":
        bin_path = folder / "tokens.bin"
        n = tokenize_files([str(folder / "wiki_tr.txt"), str(folder / "wiki_en.txt")], str(bin_path), ratios=[0.4, 0.6])
        print(f"{bin_path}: {n} tokens")
        sys.exit(0)

    if lang not in FILES:
        sys.exit("Usage: python model/data.py tr | en | tokenize")

    downloaded = hf_hub_download("wikimedia/wikipedia", FILES[lang], repo_type="dataset")
    folder.mkdir(exist_ok=True)
    out_path = folder / f"wiki_{lang}.txt"

    written = 0
    articles = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for batch in pq.ParquetFile(downloaded).iter_batches(batch_size=500, columns=["text"]):
            for article in batch.column("text").to_pylist():
                lines = [re.sub(r"\s+", " ", s).strip() for s in article.split("\n")]
                lines = [s for s in lines if len(s) >= 40]
                if sum(len(s) for s in lines) < 300:
                    continue
                for s in lines:
                    f.write(s + "\n")
                    written += len(s.encode("utf-8")) + 1
                articles += 1
            if written >= MB * 1_000_000:
                break

    print(f"{out_path}: {articles} articles, {written / 1e6:.0f} MB")
