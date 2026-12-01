"""Makes matched text pairs for stage 2 (JSONL: {"a", "b", "group"}).

Run (from root):
    python model/make_pairs.py wikipedia --lang tr --limit 100000
    python model/make_pairs.py pdf
Output: model/data_set/pairs_wiki_<lang>.jsonl and model/data_set/pairs_pdf.jsonl.
This folder is not in git. PDF pairs come from your own books and are not put in the repo.
"""
# Standard library tools.
import argparse  # reads command line options like --lang
import json  # writes each pair as one JSON line
import re  # regular expressions, for cleaning spaces
import sys  # for changing the import path
from pathlib import Path  # easy file and folder paths

ROOT = Path(__file__).resolve().parent.parent  # the project root folder
sys.path.insert(0, str(ROOT))  # common.py and textutil.py are in the root folder, so make them importable

from textutil import chunk, is_noise, section_titles, text_key  # noqa: E402  # helpers for splitting PDFs and checking text
from model.data import FILES  # noqa: E402  # the Wikipedia file names, from data.py

# Folder where the pair files are written.
DATA_CACHE = Path(__file__).resolve().parent / "data_set"


def write_pair(f, seen, a, b, group):
    """Writes a pair. If the same pair was written before (a copy of a book, etc.), skips it. Returns 1 or 0."""
    # Make a key from both texts. It is used to spot duplicates.
    key = text_key(a) + "|" + text_key(b)
    # Already written before: skip it and return 0 (nothing added).
    if key in seen:
        return 0
    seen.add(key)  # remember this pair
    # Write one line of JSON. ensure_ascii=False keeps Turkish letters readable.
    f.write(json.dumps({"a": a, "b": b, "group": group}, ensure_ascii=False) + "\n")
    return 1  # one pair written


def intro_paragraph(article):
    """First meaningful paragraph of the article (at least 80 characters). None if there is none."""
    # Go through the lines of the article.
    for line in article.split("\n"):
        # Squeeze extra spaces and remove spaces at both ends.
        s = re.sub(r"\s+", " ", line).strip()
        # The first line with 80+ characters is the intro. Return it.
        if len(s) >= 80:
            return s
    return None  # no long line found


def wikipedia(lang, limit):
    # These tools are loaded only when this command runs.
    import pyarrow.parquet as pq  # reads parquet files
    from huggingface_hub import hf_hub_download  # downloads from Hugging Face

    # Download the Wikipedia file (cached after the first time).
    downloaded = hf_hub_download("wikimedia/wikipedia", FILES[lang], repo_type="dataset")
    # Output file name, for example pairs_wiki_tr.jsonl.
    out_path = DATA_CACHE / f"pairs_wiki_{lang}.jsonl"
    count = 0  # number of pairs written
    with open(out_path, "w", encoding="utf-8") as f:
        # Read 500 articles at a time, only the title and text columns.
        for batch in pq.ParquetFile(downloaded).iter_batches(batch_size=500, columns=["title", "text"]):
            # Go through the titles and texts together.
            for title, article in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
                intro = intro_paragraph(article)  # first long paragraph
                if intro is None:  # article has no usable intro: skip it
                    continue
                # Pair: article title <-> first paragraph. Group: title (same article never lands in one batch).
                f.write(json.dumps({"a": title, "b": intro, "group": title}, ensure_ascii=False) + "\n")
                count += 1
                if count >= limit:  # reached the limit (for example 100000)
                    break
            if count >= limit:  # also stop the outer loop
                break
    print(f"{out_path}: {count} pairs")


def extract_chunks(source):
    """(section, text, chunk) list for one PDF. Empty list if there are no chunks or sections."""
    # PyMuPDF library, imported under the short name "fitz".
    import pymupdf as fitz
    from common import CHUNK_WORDS, OVERLAP_WORDS  # chunk size and overlap, in words

    # Open the PDF file.
    doc = fitz.open(source.path)
    # Table of contents: (level, title, page). Empty titles are removed.
    toc = [(lv, t.strip(), p) for lv, t, p in doc.get_toc(simple=True) if t.strip()]
    # Text of every page, numbered from 1.
    pages = [(i, page.get_text("text")) for i, page in enumerate(doc, start=1)]
    doc.close()  # close the file, we have the text now
    # Cut the pages into chunks, each with its section title.
    return chunk(pages, section_titles(toc, len(pages)), CHUNK_WORDS, OVERLAP_WORDS)


def pdf():
    from common import find_pdfs  # finds all PDF files the user has

    out_path = DATA_CACHE / "pairs_pdf.jsonl"  # output file
    seen = set()  # keys of pairs already written, to avoid duplicates
    count = 0  # number of pairs written
    with open(out_path, "w", encoding="utf-8") as f:
        # Go through the PDFs in name order.
        for path, source in sorted(find_pdfs().items()):
            # Handwritten notes have no text, so skip them.
            if source.type == "notebook":
                continue
            try:
                chunks = extract_chunks(source)
            except Exception as err:  # a broken PDF must not stop the whole run
                print(f"Warning: could not read {path}, skipped: {err}")
                continue
            # Valid chunk: has a section, is long enough (30+ words), and is not junk (table of contents, bibliography).
            valid = [bool(sec) and len(text.split()) >= 30 and not is_noise(text) for _, sec, text in chunks]
            for i, (_, section, text) in enumerate(chunks):
                if not valid[i]:  # not a good chunk: skip it
                    continue
                # Group = file name and section. Pairs in the same group are related, so they must not share a batch.
                group = f"{path}|{section}"
                # 1) Section title -> chunk from that section.
                count += write_pair(f, seen, section, text, group)
                # 2) Neighbouring chunks (same section): chunk i -> chunk i+1.
                # Only if the next chunk is valid and is in the same section.
                if i + 1 < len(chunks) and valid[i + 1] and chunks[i + 1][1] == section:
                    count += write_pair(f, seen, text, chunks[i + 1][2], group)
    print(f"{out_path}: {count} pairs")


def main():
    # Set up the command line: "wikipedia" or "pdf", each with its own options.
    p = argparse.ArgumentParser(description="Makes stage 2 pair data")
    sub = p.add_subparsers(dest="cmd", required=True)  # one sub-command is required
    w = sub.add_parser("wikipedia", help="Wikipedia: title <-> first paragraph")
    w.add_argument("--lang", choices=["tr", "en"], required=True)  # language, tr or en
    w.add_argument("--limit", type=int, default=100000)  # maximum number of pairs
    sub.add_parser("pdf", help="Your PDFs: section <-> chunk, neighbouring chunks")
    a = p.parse_args()  # read what the user typed

    DATA_CACHE.mkdir(exist_ok=True)  # create the data_set folder if missing
    # Run the chosen command.
    if a.cmd == "wikipedia":
        wikipedia(a.lang, a.limit)
    else:
        pdf()


if __name__ == "__main__":
    main()
