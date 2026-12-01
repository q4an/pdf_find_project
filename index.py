"""Converts the PDFs in the source folders to text and adds them to a searchable index.

Only new / changed PDFs are processed; deleted PDFs are removed from the index.
After adding new books, just run it again:
    python index.py
    python index.py --folder papers      # only registered folders whose path contains "papers"
"""
# Standard library tools: command line arguments, regular expressions, system exit, timing.
import argparse
import re
import sys
import time

# PyMuPDF reads PDF files. It is imported as "fitz" so the old name still works in the code below.
import pymupdf as fitz
# NumPy does the math on the embedding vectors.
import numpy as np

# embedder.py turns text into vectors (lists of numbers that capture meaning).
import embedder
# Settings and helpers from common.py.
from common import (TEXT_DIR, ROOT, OVERLAP_WORDS, CHUNK_WORDS, TRANSCRIPT_DIR,
                    connect, file_stem, find_pdfs, matches_folder)
# Helpers from textutil.py: split text into chunks, and get chapter titles.
from textutil import chunk, section_titles


def transcript_path(rel_path):
    # Path of the transcript file for this PDF (same name, in the transcript folder, ending in .md).
    return TRANSCRIPT_DIR / f"{file_stem(rel_path)}.md"


def read_transcript(rel_path):
    """Returns the '=== Sayfa N ===' sections of the transcript file as {N: text}."""
    path = transcript_path(rel_path)
    # No transcript for this PDF: return an empty result.
    if not path.exists():
        return {}
    # The "Sayfa" (page) marker is kept as is: existing transcripts use it.
    # Split the file at each "=== Sayfa N ===" line. The page number and the text after it come out as pairs.
    parts = re.split(r"^=== Sayfa (\d+) ===[^\n]*$", path.read_text(encoding="utf-8"), flags=re.M)
    # Build {page number: text}. Each text is cleaned of extra spaces at both ends.
    return {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def modified_time(pdf, rel_path):
    # Use the newer of two dates: the PDF's and its transcript's. If the transcript changes, the book is processed again.
    t = transcript_path(rel_path)
    return max(pdf.stat().st_mtime, t.stat().st_mtime if t.exists() else 0)


def table_of_contents(doc):
    # Get the outline of the PDF as (level, title, page) entries.
    toc = doc.get_toc(simple=True)  # [(level, title, page)]
    # Remove the spaces around each title and skip entries with empty titles.
    return [(lv, t.strip(), p) for lv, t, p in toc if t.strip()]


def process_book(db, pdf, rel_path, kind):
    # Open the PDF.
    doc = fitz.open(pdf)
    # Load the transcript text for this PDF, if there is one.
    transcript = read_transcript(rel_path)
    # pages: list of (page number, text). textless: count of pages with almost no text.
    pages, textless = [], 0
    # Go through every page. Numbers start at 1, as PDF viewers do.
    for i, page in enumerate(doc, start=1):
        # Use the transcript text if there is one; otherwise take the text from the PDF.
        text = transcript.get(i) or page.get_text("text")
        # Fewer than 30 characters counts as a page without text (maybe a scan).
        if len(text.strip()) < 30:
            textless += 1
        pages.append((i, text))

    # PDF metadata (title, author). "or {}" handles a PDF with no metadata.
    meta = doc.metadata or {}
    # Use the PDF's title if it has one; otherwise use the file name without ".pdf".
    title = (meta.get("title") or "").strip() or pdf.stem
    author = (meta.get("author") or "").strip()
    toc = table_of_contents(doc)

    # Plain text file: Claude can read the relevant page directly from here later.
    stem = file_stem(rel_path)
    with open(TEXT_DIR / f"{stem}.md", "w", encoding="utf-8") as f:
        # Header lines: title, source path, and a note if a transcript was used.
        f.write(f"# {title}\nSource: {rel_path}\n")
        if transcript:
            f.write(f"({len(transcript)} pages from transcript: transkript/{stem}.md)\n")
        f.write("\n")
        # Write each page under a "=== Sayfa N ===" marker, so a page can be found later.
        for no, text in pages:
            f.write(f"\n=== Sayfa {no} ===\n{text}")
    # Second file: the table of contents, indented by level. Two spaces per level.
    with open(TEXT_DIR / f"{stem}.icindekiler.md", "w", encoding="utf-8") as f:
        f.write(f"# Table of contents: {title}\n(Page numbers are PDF pages)\n\n")
        for level, t, p in toc:
            f.write(f"{'  ' * (level - 1)}- {t} — p. {p}\n")

    # Cut the book into chunks of about CHUNK_WORDS words. Neighbouring chunks share OVERLAP_WORDS words,
    # so an idea that falls on a boundary is not lost. Each chunk is (page, section title, text).
    chunks = chunk(pages, section_titles(toc, len(pages)), CHUNK_WORDS, OVERLAP_WORDS)
    # The section title goes into the embedded text so a chunk "knows" which chapter it is in.
    # Turn all chunk texts into vectors and store them as float16 (half size, small loss of precision).
    # If there are no chunks, use an empty list.
    vectors = np.asarray(embedder.embed_passages(
        [f"{sec}. {t}" if sec else t for _, sec, t in chunks]), dtype=np.float16) if chunks else []

    # "with db:" runs everything inside one transaction. Either all rows are saved, or none are.
    with db:
        # Add the book row. embedder.NAME is saved too, so we know which model made the vectors.
        cur = db.execute(
            "INSERT INTO kitap(yol, boyut, degisme, baslik, yazar, sayfa, metinsiz_sayfa, tur, model)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (rel_path, pdf.stat().st_size, modified_time(pdf, rel_path), title, author, len(pages), textless,
             kind, embedder.NAME),
        )
        # The id of the book row, used to link its chunks to it.
        book_id = cur.lastrowid
        # Add each chunk with its vector, then add the same text to the keyword index (FTS).
        for (no, section, text), v in zip(chunks, vectors):
            pid = db.execute(
                "INSERT INTO parca(kitap_id, sayfa, metin, vektor, bolum) VALUES (?,?,?,?,?)",
                (book_id, no, text, v.tobytes(), section),
            ).lastrowid
            db.execute("INSERT INTO parca_fts(rowid, metin) VALUES (?,?)", (pid, text))
    # Return the numbers for the progress message.
    return len(pages), len(chunks), textless


def delete_book(db, book_id):
    # Remove everything for one book in one transaction.
    with db:
        # First remove each chunk from the keyword index. FTS needs the old text to do this.
        for pid, text in db.execute("SELECT id, metin FROM parca WHERE kitap_id=?", (book_id,)).fetchall():
            db.execute("INSERT INTO parca_fts(parca_fts, rowid, metin) VALUES('delete', ?, ?)", (pid, text))
        # Then delete the chunk rows and the book row itself.
        db.execute("DELETE FROM parca WHERE kitap_id=?", (book_id,))
        db.execute("DELETE FROM kitap WHERE id=?", (book_id,))


def write_catalog(db):
    # Read all books, sorted by path (ignoring upper and lower case).
    rows = db.execute(
        "SELECT yol, baslik, yazar, sayfa, metinsiz_sayfa, tur FROM kitap ORDER BY yol COLLATE NOCASE"
    ).fetchall()
    # Remove "|" from text, so it does not break the Markdown table. Empty values become "".
    clean = lambda s: (s or "").replace("|", "/")
    # Two sections in the catalog: everything except notebooks, and notebooks.
    sections = [("Books and papers", lambda t: t != "notebook"), ("Notebooks", lambda t: t == "notebook")]
    # The file name KAYNAKLAR.md is kept: it is an existing on-disk name.
    with open(ROOT / "KAYNAKLAR.md", "w", encoding="utf-8") as f:
        # Title and total count at the top.
        f.write("# Source Catalog\n\n(Generated automatically — updated every time `python index.py` runs.)\n\n")
        f.write(f"{len(rows)} sources in total.\n")
        # Write one section (heading and table) for each group.
        for heading, pick in sections:
            # Keep only the rows that belong to this group.
            part = [r for r in rows if pick(r[5])]
            f.write(f"\n## {heading} ({len(part)})\n\n")
            # Table header and the line that separates header from rows.
            f.write("| File | Type | Title (PDF metadata) | Author | Pages | Note |\n|---|---|---|---|---|---|\n")
            for path, title, author, pages, textless, kind in part:
                # Note column: warn if most pages have no text, or just give the count if there are more than 5.
                note = ""
                if pages and textless / pages > 0.5:
                    note = "⚠ mostly scanned, no text"
                elif textless > 5:
                    note = f"{textless} pages without text"
                f.write(f"| {clean(path)} | {kind} | {clean(title)} | {clean(author)} | {pages} | {note} |\n")


def main(folder=""):
    # Make sure the text folder exists, then open the database.
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    db = connect()
    # Load the books already in the index. For each one: id, size, modification time, type, and model (empty if None).
    existing = {path: (book_id, size, mtime, kind, emb or "") for book_id, path, size, mtime, kind, emb in
                db.execute("SELECT id, yol, boyut, degisme, tur, model FROM kitap")}

    # All PDFs currently in the registered folders.
    pdfs = find_pdfs()

    # Remove books whose PDF was deleted from the folder.
    for path, (book_id, *_) in existing.items():
        if path not in pdfs:
            print(f"Deleted, removing from index: {path}")
            delete_book(db, book_id)

    # Books that need processing (new or changed).
    todo = []
    # Go through the PDFs in name order. Skip the ones outside the --folder filter.
    for path, src in sorted(pdfs.items()):
        if not matches_folder(src, folder):
            continue
        p = src.path
        if path in existing:
            book_id, size, mtime, kind, emb = existing[path]
            # Re-process when the file changed or it was embedded with another model (or none).
            # abs(...) < 1 allows a tiny difference in the time stamp.
            if (size == p.stat().st_size and abs(mtime - modified_time(p, path)) < 1
                    and emb == embedder.NAME):
                # Nothing changed except the type (book, paper, notebook). Update only the type, no need to embed again.
                if kind != src.type:  # only the type changed: no need to re-embed
                    with db:
                        db.execute("UPDATE kitap SET tur=? WHERE id=?", (src.type, book_id))
                # Skip this book, it is up to date.
                continue
            # Something changed: delete the old entry, so it is added again below.
            delete_book(db, book_id)
        todo.append((path, p, src.type))

    print(f"{len(pdfs)} PDFs found, {len(todo)} to process.")
    if todo:
        # Without an embedding model, vectors cannot be made. Stop with a message.
        if not embedder.NAME:
            sys.exit("No embedding model yet: fill in embedder.py first.")
        # Remember the start time to show elapsed seconds.
        start = time.time()
        # Process each book. "i" starts at 1 for the progress counter.
        for i, (path, p, kind) in enumerate(todo, 1):
            # One broken PDF should not stop the rest, so errors are printed and the loop goes on.
            try:
                n_pages, n_chunks, textless = process_book(db, p, path, kind)
                # Extra note about pages without text, only if there are some.
                extra = f", {textless} pages without text" if textless else ""
                print(f"[{i}/{len(todo)}] {path}: {n_pages} pages, {n_chunks} chunks{extra}  ({time.time() - start:.0f} s)", flush=True)
            except Exception as e:
                print(f"[{i}/{len(todo)}] ERROR {path}: {e}", flush=True)

    # Rewrite the catalog file and print the final totals.
    write_catalog(db)
    books, chunks = db.execute("SELECT (SELECT COUNT(*) FROM kitap), (SELECT COUNT(*) FROM parca)").fetchone()
    print(f"Done. The index has {books} books, {chunks} chunks. Catalog: KAYNAKLAR.md")


# This block runs only when index.py is started directly (python index.py), not when it is imported.
if __name__ == "__main__":
    # Set up the command line options. The description is shown with --help.
    ap = argparse.ArgumentParser(description="Index the registered PDF folders")
    # --folder: optional text to limit which registered folders are indexed.
    ap.add_argument("--folder", default="", help="only registered folders whose path contains this text")
    # Read the options and start the main work.
    main(ap.parse_args().folder)
