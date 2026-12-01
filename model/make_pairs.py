import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from textutil import chunk, is_noise, section_titles, text_key
from model.data import FILES

DATA_CACHE = Path(__file__).resolve().parent / "data_set"


def write_pair(f, seen, a, b, group):
    key = text_key(a) + "|" + text_key(b)
    if key in seen:
        return 0
    seen.add(key)
    f.write(json.dumps({"a": a, "b": b, "group": group}, ensure_ascii=False) + "\n")
    return 1


def intro_paragraph(article):
    for line in article.split("\n"):
        s = re.sub(r"\s+", " ", line).strip()
        if len(s) >= 80:
            return s
    return None


def wikipedia(lang, limit):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download("wikimedia/wikipedia", FILES[lang], repo_type="dataset")
    out_path = DATA_CACHE / f"pairs_wiki_{lang}.jsonl"
    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for batch in pq.ParquetFile(downloaded).iter_batches(batch_size=500, columns=["title", "text"]):
            for title, article in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
                intro = intro_paragraph(article)
                if intro is None:
                    continue
                f.write(json.dumps({"a": title, "b": intro, "group": title}, ensure_ascii=False) + "\n")
                count += 1
                if count >= limit:
                    break
            if count >= limit:
                break
    print(f"{out_path}: {count} pairs")


def extract_chunks(source):
    import pymupdf as fitz
    from common import CHUNK_WORDS, OVERLAP_WORDS

    doc = fitz.open(source.path)
    toc = [(lv, t.strip(), p) for lv, t, p in doc.get_toc(simple=True) if t.strip()]
    pages = [(i, page.get_text("text")) for i, page in enumerate(doc, start=1)]
    doc.close()
    return chunk(pages, section_titles(toc, len(pages)), CHUNK_WORDS, OVERLAP_WORDS)


def pdf():
    from common import find_pdfs

    out_path = DATA_CACHE / "pairs_pdf.jsonl"
    seen = set()
    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for path, source in sorted(find_pdfs().items()):
            if source.type == "notebook":
                continue
            try:
                chunks = extract_chunks(source)
            except Exception as err:
                print(f"Warning: could not read {path}, skipped: {err}")
                continue
            valid = [bool(sec) and len(text.split()) >= 30 and not is_noise(text) for _, sec, text in chunks]
            for i, (_, section, text) in enumerate(chunks):
                if not valid[i]:
                    continue
                group = f"{path}|{section}"
                count += write_pair(f, seen, section, text, group)
                if i + 1 < len(chunks) and valid[i + 1] and chunks[i + 1][1] == section:
                    count += write_pair(f, seen, text, chunks[i + 1][2], group)
    print(f"{out_path}: {count} pairs")


def main():
    p = argparse.ArgumentParser(description="Makes stage 2 pair data")
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wikipedia", help="Wikipedia: title <-> first paragraph")
    w.add_argument("--lang", choices=["tr", "en"], required=True)
    w.add_argument("--limit", type=int, default=100000)
    sub.add_parser("pdf", help="Your PDFs: section <-> chunk, neighbouring chunks")
    a = p.parse_args()

    DATA_CACHE.mkdir(exist_ok=True)
    if a.cmd == "wikipedia":
        wikipedia(a.lang, a.limit)
    else:
        pdf()


if __name__ == "__main__":
    main()
