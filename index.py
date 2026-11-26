"""Converts the PDFs in the source folders to text and adds them to a searchable index.

Only new / changed PDFs are processed; deleted PDFs are removed from the index.
After adding new books, just run it again:
    python index.py
    python index.py --folder papers      # only registered folders whose path contains "papers"
"""
import argparse
import re
import sys
import time

import pymupdf as fitz
import numpy as np

import embedder
from common import (TEXT_DIR, ROOT, OVERLAP_WORDS, CHUNK_WORDS, TRANSCRIPT_DIR,
                    connect, file_stem, find_pdfs, matches_folder)
from textutil import chunk, section_titles


def transcript_path(rel_path):
    return TRANSCRIPT_DIR / f"{file_stem(rel_path)}.md"


def read_transcript(rel_path):
    """Returns the '=== Sayfa N ===' sections of the transcript file as {N: text}."""
    path = transcript_path(rel_path)
    if not path.exists():
        return {}
    # The "Sayfa" (page) marker is kept as is: existing transcripts use it.
    parts = re.split(r"^=== Sayfa (\d+) ===[^\n]*$", path.read_text(encoding="utf-8"), flags=re.M)
    return {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def modified_time(pdf, rel_path):
    t = transcript_path(rel_path)
    return max(pdf.stat().st_mtime, t.stat().st_mtime if t.exists() else 0)


def table_of_contents(doc):
    toc = doc.get_toc(simple=True)  # [(level, title, page)]
    return [(lv, t.strip(), p) for lv, t, p in toc if t.strip()]


def process_book(db, pdf, rel_path, kind):
    doc = fitz.open(pdf)
    transcript = read_transcript(rel_path)
    pages, textless = [], 0
    for i, page in enumerate(doc, start=1):
        text = transcript.get(i) or page.get_text("text")
        if len(text.strip()) < 30:
            textless += 1
        pages.append((i, text))

    meta = doc.metadata or {}
    title = (meta.get("title") or "").strip() or pdf.stem
    author = (meta.get("author") or "").strip()
    toc = table_of_contents(doc)

    # Plain text file: Claude can read the relevant page directly from here later.
    stem = file_stem(rel_path)
    with open(TEXT_DIR / f"{stem}.md", "w", encoding="utf-8") as f:
        f.write(f"# {title}\nSource: {rel_path}\n")
        if transcript:
            f.write(f"({len(transcript)} pages from transcript: transkript/{stem}.md)\n")
        f.write("\n")
        for no, text in pages:
            f.write(f"\n=== Sayfa {no} ===\n{text}")
    with open(TEXT_DIR / f"{stem}.icindekiler.md", "w", encoding="utf-8") as f:
        f.write(f"# Table of contents: {title}\n(Page numbers are PDF pages)\n\n")
        for level, t, p in toc:
            f.write(f"{'  ' * (level - 1)}- {t} — p. {p}\n")

    chunks = chunk(pages, section_titles(toc, len(pages)), CHUNK_WORDS, OVERLAP_WORDS)
    # The section title goes into the embedded text so a chunk "knows" which chapter it is in.
    vectors = np.asarray(embedder.embed_passages(
        [f"{sec}. {t}" if sec else t for _, sec, t in chunks]), dtype=np.float16) if chunks else []

    with db:
        cur = db.execute(
            "INSERT INTO kitap(yol, boyut, degisme, baslik, yazar, sayfa, metinsiz_sayfa, tur, model)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (rel_path, pdf.stat().st_size, modified_time(pdf, rel_path), title, author, len(pages), textless,
             kind, embedder.NAME),
        )
        book_id = cur.lastrowid
        for (no, section, text), v in zip(chunks, vectors):
            pid = db.execute(
                "INSERT INTO parca(kitap_id, sayfa, metin, vektor, bolum) VALUES (?,?,?,?,?)",
                (book_id, no, text, v.tobytes(), section),
            ).lastrowid
            db.execute("INSERT INTO parca_fts(rowid, metin) VALUES (?,?)", (pid, text))
    return len(pages), len(chunks), textless


def delete_book(db, book_id):
    with db:
        for pid, text in db.execute("SELECT id, metin FROM parca WHERE kitap_id=?", (book_id,)).fetchall():
            db.execute("INSERT INTO parca_fts(parca_fts, rowid, metin) VALUES('delete', ?, ?)", (pid, text))
        db.execute("DELETE FROM parca WHERE kitap_id=?", (book_id,))
        db.execute("DELETE FROM kitap WHERE id=?", (book_id,))


def write_catalog(db):
    rows = db.execute(
        "SELECT yol, baslik, yazar, sayfa, metinsiz_sayfa, tur FROM kitap ORDER BY yol COLLATE NOCASE"
    ).fetchall()
    clean = lambda s: (s or "").replace("|", "/")
    sections = [("Books and papers", lambda t: t != "notebook"), ("Notebooks", lambda t: t == "notebook")]
    # The file name KAYNAKLAR.md is kept: it is an existing on-disk name.
    with open(ROOT / "KAYNAKLAR.md", "w", encoding="utf-8") as f:
        f.write("# Source Catalog\n\n(Generated automatically — updated every time `python index.py` runs.)\n\n")
        f.write(f"{len(rows)} sources in total.\n")
        for heading, pick in sections:
            part = [r for r in rows if pick(r[5])]
            f.write(f"\n## {heading} ({len(part)})\n\n")
            f.write("| File | Type | Title (PDF metadata) | Author | Pages | Note |\n|---|---|---|---|---|---|\n")
            for path, title, author, pages, textless, kind in part:
                note = ""
                if pages and textless / pages > 0.5:
                    note = "⚠ mostly scanned, no text"
                elif textless > 5:
                    note = f"{textless} pages without text"
                f.write(f"| {clean(path)} | {kind} | {clean(title)} | {clean(author)} | {pages} | {note} |\n")


def main(folder=""):
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    db = connect()
    existing = {path: (book_id, size, mtime, kind, emb or "") for book_id, path, size, mtime, kind, emb in
                db.execute("SELECT id, yol, boyut, degisme, tur, model FROM kitap")}

    pdfs = find_pdfs()

    for path, (book_id, *_) in existing.items():
        if path not in pdfs:
            print(f"Deleted, removing from index: {path}")
            delete_book(db, book_id)

    todo = []
    for path, src in sorted(pdfs.items()):
        if not matches_folder(src, folder):
            continue
        p = src.path
        if path in existing:
            book_id, size, mtime, kind, emb = existing[path]
            # Re-process when the file changed or it was embedded with another model (or none).
            if (size == p.stat().st_size and abs(mtime - modified_time(p, path)) < 1
                    and emb == embedder.NAME):
                if kind != src.type:  # only the type changed: no need to re-embed
                    with db:
                        db.execute("UPDATE kitap SET tur=? WHERE id=?", (src.type, book_id))
                continue
            delete_book(db, book_id)
        todo.append((path, p, src.type))

    print(f"{len(pdfs)} PDFs found, {len(todo)} to process.")
    if todo:
        if not embedder.NAME:
            sys.exit("No embedding model yet: fill in embedder.py first.")
        start = time.time()
        for i, (path, p, kind) in enumerate(todo, 1):
            try:
                n_pages, n_chunks, textless = process_book(db, p, path, kind)
                extra = f", {textless} pages without text" if textless else ""
                print(f"[{i}/{len(todo)}] {path}: {n_pages} pages, {n_chunks} chunks{extra}  ({time.time() - start:.0f} s)", flush=True)
            except Exception as e:
                print(f"[{i}/{len(todo)}] ERROR {path}: {e}", flush=True)

    write_catalog(db)
    books, chunks = db.execute("SELECT (SELECT COUNT(*) FROM kitap), (SELECT COUNT(*) FROM parca)").fetchone()
    print(f"Done. The index has {books} books, {chunks} chunks. Catalog: KAYNAKLAR.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Index the registered PDF folders")
    ap.add_argument("--folder", default="", help="only registered folders whose path contains this text")
    main(ap.parse_args().folder)
