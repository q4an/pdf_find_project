# pdf_find_project

English | [Türkçe](README.tr.md)

Search your own PDF library by **meaning** and by **keywords**, fully offline, with an embedding model
that is trained from scratch in this repo (a ~46M-parameter transformer encoder, plain PyTorch).This is like a medicine for privacy especially for resercher.This is one of my portfolio projects, I want to learn model building and tokenization , İf you want more efficient local search chech my other projects pdf_find_local.

> **Status:** the search tool and the training code are finished, but **no trained weights are included**.
> `index.py` needs `model/weights/own-v1.pt`, so you must train the model first (days on one GPU, see
> [model/README.md](model/README.md)). If you just want a working search today, use the sibling project
> **[pdf_find_local](https://github.com/q4an/pdf_find_local)**, which uses a ready-made embedding model.

## How it works

```
PDFs ──► index.py ──► SQLite (text + vectors + FTS5) ◄── search.py ◄── your query
            │                                                │
            └──────────── embedder.py (own-v1 model) ◄───────┘
```

- `index.py` reads each PDF page by page, cuts it into overlapping chunks (180 words, labeled with the
  section from the table of contents), turns each chunk into a 512-number vector and stores everything in SQLite.
- `search.py` runs two searches and merges them with reciprocal rank fusion (RRF):
  keyword search (SQLite FTS5, BM25) and semantic search (vector similarity).
  Table-of-contents and reference-list chunks are pushed down, and copies of the same book are shown once.
- Even if the model is weak, the keyword list keeps the results useful.

## Setup

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # install the right torch build for your machine first
cp settings.example.json settings.json         # list your PDF folders under "resources"
```

Or register folders from the command line:

```
python resource.py add ~/Documents/books --prefix books/ --type book
python resource.py list
```

Types: `book`, `paper`, `notebook` (handwritten notes, never OCR'd).

## Use

```
python index.py                       # index all registered folders (incremental)
python search.py "heat equation"      # hybrid search, top 8
python search.py "query" -k 15        # more results
python search.py "query" --book rudin # only files whose path contains "rudin"
python search.py "query" --type paper # only one source type
python search.py "query" --keyword    # keyword only  (--semantic: meaning only)
python search.py "query" --image      # save each result page as PNG
python ocr.py                         # OCR for scanned PDFs (needs easyocr)
python update.py                      # OCR + index in one go
```

## Train your own model

Everything lives in [`model/`](model/): BPE tokenizer, MLM pretraining on Wikipedia (Turkish + English),
contrastive fine-tuning on matching pairs, and sanity checks. The step-by-step commands are in
[model/README.md](model/README.md). Sizes: BASE ≈ 46M parameters (12 layers, 512 dim), PILOT ≈ 10M
(for a quick end-to-end test). Design target: one 4 GB GPU (not benchmarked yet).

## Files

| File | Job |
|---|---|
| `index.py` | read PDFs, chunk, embed, write the database |
| `search.py` | hybrid search (BM25 + vectors + RRF) |
| `embedder.py` | loads the trained model; the only link between search and `model/` |
| `common.py` | settings, paths, database connection |
| `textutil.py` | chunking, section titles, noise detection |
| `resource.py` | add/list/remove PDF folders |
| `ocr.py`, `update.py` | OCR for scanned pages, one-shot update |
| `download_literature.py` | download the PDFs from a markdown literature list |
| `model/` | tokenizer, network, training and checks |

## Privacy and data

Your PDFs, extracted text, the index (`veri/`, `metin/`, `transkript/`) and `settings.json` stay on
your machine and are git-ignored. Trained weights and Wikipedia training data are not in the repo either
(Wikipedia text is CC BY-SA; check its terms before sharing weights).

## License

MIT, see [LICENSE](LICENSE).
