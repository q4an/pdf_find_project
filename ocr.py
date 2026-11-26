"""Converts printed but scanned PDFs (no text layer) to text with free local OCR.

Output goes to transkript/<name>.md; index.py uses that file automatically.
Folders registered with type "notebook" (handwritten notes) are skipped — transcribe those by hand/with an assistant.
PDFs that already have a transcript are skipped. If interrupted, it resumes from the last page.

    python ocr.py                 # all printed PDFs without text
    python ocr.py haberman        # only those with 'haberman' in the name
    python ocr.py --folder papers # only registered folders whose path contains "papers"
Then:  python index.py
"""
import argparse
import re

import numpy as np
import pymupdf

from common import TRANSCRIPT_DIR, connect, file_stem, find_pdfs, matches_folder

DPI = 200
THRESHOLD = 30  # pages with fewer characters than this count as "textless"


def textless_pages(doc):
    return [i for i, s in enumerate(doc, start=1) if len(s.get_text().strip()) < THRESHOLD]


def needs_ocr(pages, textless):
    return textless >= max(3, 0.3 * pages)


def main(name_filter="", folder=""):
    name_filter = name_filter.lower()
    # PDFs already in the index and unchanged are not opened; the textless count comes from the index.
    indexed = {path: (size, mtime, pages, textless) for path, size, mtime, pages, textless in
               connect().execute("SELECT yol, boyut, degisme, sayfa, metinsiz_sayfa FROM kitap")}
    candidates, opened = [], 0
    for path, src in sorted(find_pdfs().items()):
        p = src.path
        if src.type == "notebook" or name_filter not in path.lower() or not matches_folder(src, folder):
            continue
        if (TRANSCRIPT_DIR / f"{file_stem(path)}.md").exists():
            continue
        st = p.stat()
        record = indexed.get(path)
        if record and record[0] == st.st_size and st.st_mtime <= record[1] + 1:
            if not needs_ocr(record[2], record[3]):
                continue
        doc = pymupdf.open(p)
        opened += 1
        empty = textless_pages(doc)
        if needs_ocr(len(doc), len(empty)):
            candidates.append((path, p, empty))
    print(f"{opened} PDFs checked (the others are in the index and unchanged).")

    print(f"{len(candidates)} PDFs to OCR:")
    for path, _, empty in candidates:
        print(f"  {path} ({len(empty)} textless pages)")
    if not candidates:
        return

    import easyocr
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    for path, p, empty in candidates:
        target = TRANSCRIPT_DIR / f"{file_stem(path)}.md"
        partial = target.with_suffix(".md.yarim")
        done = set()
        if partial.exists():
            # The "Sayfa" (page) marker is kept: index.py parses it.
            done = {int(n) for n in re.findall(r"^=== Sayfa (\d+) ===", partial.read_text(encoding="utf-8"), re.M)}
        doc = pymupdf.open(p)
        with open(partial, "a", encoding="utf-8") as f:
            if not done:
                f.write(f"<!-- OCR (easyocr, automatic): {path} -->\n")
            for n in empty:
                if n in done:
                    continue
                pix = doc[n - 1].get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                lines = reader.readtext(img, detail=0, paragraph=True)
                f.write(f"\n=== Sayfa {n} ===\n" + "\n".join(lines) + "\n")
                f.flush()
                if n % 25 == 0:
                    print(f"  {path}: page {n}/{len(doc)}", flush=True)
        partial.replace(target)
        print(f"Done: {path} -> {target.name}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="OCR scanned PDFs")
    ap.add_argument("name", nargs="?", default="", help="only PDFs with this text in their index path")
    ap.add_argument("--folder", default="", help="only registered folders whose path contains this text")
    a = ap.parse_args()
    main(a.name, a.folder)
