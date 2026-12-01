import argparse  # reads command line options like "wikipedia" or "pdf"
import json  # writes each pair as one JSON line
import re  # regular expressions, for cleaning text
import sys  # used to change the import search path
from pathlib import Path  # easy file path handling

ROOT = Path(__file__).resolve().parent.parent  # the project root folder
sys.path.insert(0, str(ROOT))  # add project root so the imports below work

from textutil import chunk, is_noise, section_titles, text_key  # helpers for cutting PDFs into chunks and checking text
from model.data import FILES  # Wikipedia file names per language

DATA_CACHE = Path(__file__).resolve().parent / "data_set"  # folder where the pair files are saved


def write_pair(f, seen, a, b, group):  # write one pair, but skip it if we already wrote it
    key = text_key(a) + "|" + text_key(b)  # make a key from both texts, to spot duplicates
    if key in seen:  # this pair was already written
        return 0  # write nothing and count 0
    seen.add(key)  # remember this pair
    f.write(json.dumps({"a": a, "b": b, "group": group}, ensure_ascii=False) + "\n")  # write one JSON line with a, b and group
    return 1  # count 1 pair written


def intro_paragraph(article):  # find the first real paragraph of a Wikipedia article
    for line in article.split("\n"):  # go through the lines of the article
        s = re.sub(r"\s+", " ", line).strip()  # squeeze extra spaces and trim the line
        if len(s) >= 80:  # the first line with at least 80 characters is the intro
            return s  # give it back
    return None  # no long line found


def wikipedia(lang, limit):  # make title and first-paragraph pairs from Wikipedia
    import pyarrow.parquet as pq  # tool to read parquet files
    from huggingface_hub import hf_hub_download  # tool to download files from Hugging Face

    downloaded = hf_hub_download("wikimedia/wikipedia", FILES[lang], repo_type="dataset")  # download the file (cached after the first time)
    out_path = DATA_CACHE / f"pairs_wiki_{lang}.jsonl"  # output file for this language
    count = 0  # pairs written so far
    with open(out_path, "w", encoding="utf-8") as f:  # open the output file
        for batch in pq.ParquetFile(downloaded).iter_batches(batch_size=500, columns=["title", "text"]):  # read 500 articles at a time, title and text only
            for title, article in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):  # go through each title with its article
                intro = intro_paragraph(article)  # find the intro paragraph
                if intro is None:  # no intro found
                    continue  # skip this article
                f.write(json.dumps({"a": title, "b": intro, "group": title}, ensure_ascii=False) + "\n")  # title is "a", intro is "b", title is also the group
                count += 1  # one more pair
                if count >= limit:  # reached the pair limit
                    break  # stop this batch
            if count >= limit:  # reached the pair limit
                break  # stop reading more batches
    print(f"{out_path}: {count} pairs")  # show how many pairs were written


def extract_chunks(source):  # read a PDF and cut it into chunks
    import pymupdf as fitz  # PDF library
    from common import CHUNK_WORDS, OVERLAP_WORDS  # chunk size and overlap, in words

    doc = fitz.open(source.path)  # open the PDF
    toc = [(lv, t.strip(), p) for lv, t, p in doc.get_toc(simple=True) if t.strip()]  # read the table of contents, skipping empty titles
    pages = [(i, page.get_text("text")) for i, page in enumerate(doc, start=1)]  # get the text of every page, numbered from 1
    doc.close()  # close the PDF file
    return chunk(pages, section_titles(toc, len(pages)), CHUNK_WORDS, OVERLAP_WORDS)  # cut the text into chunks, each with a section name


def pdf():  # make pairs from your own PDFs
    from common import find_pdfs  # finds all PDFs in the project

    out_path = DATA_CACHE / "pairs_pdf.jsonl"  # output file
    seen = set()  # keys of pairs already written, to avoid duplicates
    count = 0  # pairs written so far
    with open(out_path, "w", encoding="utf-8") as f:  # open the output file
        for path, source in sorted(find_pdfs().items()):  # go through the PDFs in name order
            if source.type == "notebook":  # notebooks are not PDFs to read here
                continue  # skip them
            try:  # try to read the PDF
                chunks = extract_chunks(source)  # get its chunks
            except Exception as err:  # reading failed (broken file, etc.)
                print(f"Warning: could not read {path}, skipped: {err}")  # show a warning
                continue  # skip this PDF and go on
            valid = [bool(sec) and len(text.split()) >= 30 and not is_noise(text) for _, sec, text in chunks]  # a chunk is good if it has a section, 30+ words and is not noise
            for i, (_, section, text) in enumerate(chunks):  # go through each chunk
                if not valid[i]:  # bad chunk
                    continue  # skip it
                group = f"{path}|{section}"  # group = file name plus section, so chunks of one section are not in one batch
                count += write_pair(f, seen, section, text, group)  # pair 1: section title and its chunk text
                if i + 1 < len(chunks) and valid[i + 1] and chunks[i + 1][1] == section:  # next chunk is good and in the same section
                    count += write_pair(f, seen, text, chunks[i + 1][2], group)  # pair 2: this chunk and the next one
    print(f"{out_path}: {count} pairs")  # show how many pairs were written


def main():  # read the command line and run the right job
    p = argparse.ArgumentParser(description="Makes stage 2 pair data")  # set up the command line parser
    sub = p.add_subparsers(dest="cmd", required=True)  # two commands: wikipedia and pdf; one must be given
    w = sub.add_parser("wikipedia", help="Wikipedia: title <-> first paragraph")  # the wikipedia command
    w.add_argument("--lang", choices=["tr", "en"], required=True)  # language, must be tr or en
    w.add_argument("--limit", type=int, default=100000)  # max number of pairs, default 100000
    sub.add_parser("pdf", help="Your PDFs: section <-> chunk, neighbouring chunks")  # the pdf command, no options
    a = p.parse_args()  # read what the user typed

    DATA_CACHE.mkdir(exist_ok=True)  # create the output folder if needed
    if a.cmd == "wikipedia":  # user picked wikipedia
        wikipedia(a.lang, a.limit)  # run the Wikipedia job
    else:  # otherwise it is pdf
        pdf()  # run the PDF job


if __name__ == "__main__":  # this block runs only when the file is started directly
    main()  # start the program
