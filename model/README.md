# model/: our own search model

English | [Türkçe](README.tr.md)

A small transformer encoder written from scratch in PyTorch (~46M parameters, 12 layers, 512 dim).
It turns text into a 512-number vector. `embedder.py` uses this model, and `index.py` and `search.py`
work through the embedder. Detailed plan: [docs/PLAN.md](../docs/PLAN.md) (Turkish).

## Training stages

1. Stage 1 (`pretrain.py`): masked language modeling (MLM) on raw Turkish and English text.
2. Stage 2 (`finetune.py`): contrastive learning (InfoNCE) with matching pairs.

## Folder layout

```
model/
  README.md        this file (English)
  README.tr.md     Turkish version
  config.py        model sizes (base, pilot)
  tokenizer.py     BPE tokenizer training
  network.py       encoder: embedding, attention, layers, pooling
  data.py          data download and token file preparation
  pretrain.py      stage 1 (MLM)
  make_pairs.py    stage 2 pair data (Wikipedia and your own PDFs)
  finetune.py      stage 2 (InfoNCE)
  train_utils.py   checkpoints, resume, log
  check.py         sanity checks
  data_set/        raw text, token file, pairs (not in git)
  weights/         tokenizer.json, pretrained.pt, own-v1.pt (not in git)
```

## Commands, in order

Run from the project root.

```
pdf_find_venv/bin/python model/data.py tr
pdf_find_venv/bin/python model/data.py en
pdf_find_venv/bin/python model/tokenizer.py model/data_set/wiki_tr.txt model/data_set/wiki_en.txt
pdf_find_venv/bin/python model/data.py tokenize
pdf_find_venv/bin/python -m model.check params
pdf_find_venv/bin/python -m model.check tokenizer
pdf_find_venv/bin/python -m model.check overfit
pdf_find_venv/bin/python -m model.check speed
systemd-inhibit --what=idle:sleep:handle-lid-switch pdf_find_venv/bin/python -m model.pretrain --config base --data model/data_set/tokens.bin --tokens 400000000 --resume
pdf_find_venv/bin/python model/make_pairs.py wikipedia --lang tr --limit 100000
pdf_find_venv/bin/python model/make_pairs.py pdf
pdf_find_venv/bin/python -m model.finetune --config base --pretrained model/weights/pretrained.pt --pairs model/data_set/pairs_wiki_tr.jsonl model/data_set/pairs_pdf.jsonl --resume
pdf_find_venv/bin/python -m model.check pairs
pdf_find_venv/bin/python index.py
pdf_find_venv/bin/python search.py "search query"
```

Notes:
- `check overfit` and `check speed` need a GPU. `check tokenizer` and `check params` also run on CPU.
- Checkpoints are written to `model/weights/` during training. `--resume` continues where it stopped.
- The output of `make_pairs.py pdf` (`pairs_pdf.jsonl`) comes from your own PDFs. It is not committed.
- `check pairs` is a sanity check, not a benchmark. Held-out pairs are picked by the rule line number % 20 == 0.

## Licenses and sharing

- Training data comes from Wikipedia dumps. Wikipedia content is under CC BY-SA 4.0.
- Trained weights (`weights/`) may count as derived from Wikipedia data, so CC BY-SA terms may apply.
- Data (`data_set/`) and weights are not committed. Check the CC BY-SA terms before sharing.
- Your own PDFs go into the pair data. That data is not shared.

## Per-file notes

- `check.py`: health checks. Run `python -m model.check params | tokenizer | overfit | speed | pairs | all` from the root. `overfit` and `speed` need a GPU and torch. `pairs` needs `model/weights/own-v1.pt`.
- `config.py`: model sizes and special token ids. `from model.config import get_config, PAD, UNK, CLS, SEP, MASK`. BASE is about 46M parameters, PILOT about 10M (for small tests).
- `data.py`: downloads a Wikipedia slice (`python model/data.py tr` or `en`, writes `model/data_set/wiki_<lang>.txt`) and turns text into a token file (`tokenize_files` writes it, `TokenStream` reads it). Masking and pair data are here too. Source: wikimedia/wikipedia (CC BY-SA).
- `finetune.py`: stage 2, contrastive learning (InfoNCE) from the stage 1 weights. `python -m model.finetune --pairs model/data_set/pairs_wiki_tr.jsonl model/data_set/pairs_pdf.jsonl`. Output: `model/weights/own-v1.pt`. Checkpoints go to `model/weights/ckpt/`; continue with `--resume`.
- `make_pairs.py`: makes matched text pairs for stage 2 (JSONL: `{"a", "b", "group"}`). `python model/make_pairs.py wikipedia --lang tr --limit 100000` and `python model/make_pairs.py pdf`. Output: `model/data_set/pairs_wiki_<lang>.jsonl` and `pairs_pdf.jsonl`. PDF pairs come from your own books and are not put in the repo.
- `network.py`: the transformer encoder (plain PyTorch). `from model.network import Encoder, count_params`. Not run directly.
- `pretrain.py`: stage 1, masked word prediction (MLM). `python -m model.pretrain --config base --tokens 500000000`. If it stops, run the same command with `--resume`. Output: `model/weights/pretrained.pt`, log: `model/weights/pretrain.log`.
- `tokenizer.py`: trains the BPE vocabulary. `python model/tokenizer.py model/data_set/wiki_tr.txt model/data_set/wiki_en.txt`. Output: `model/weights/tokenizer.json`.
- `train_utils.py`: seed, learning rate, checkpoints, logger. Imported by `pretrain.py` and `finetune.py`.
- `../embedder.py`: text to 512-number unit-length vector. `index.py` and `search.py` only use `NAME`, `embed_passages` and `embed_query`. Needs `model/weights/tokenizer.json` and `model/weights/own-v1.pt` (train first). `embed_passages(texts)` returns `(n, 512)` float32 with L2-normalized rows; `embed_query(text)` returns `(512,)`. If `NAME` changes, `index.py` re-indexes all books.
