"""Converts printed but scanned PDFs (no text layer) to text with free local OCR.

Output goes to transkript/<name>.md; index.py uses that file automatically.
Folders registered with type "notebook" (handwritten notes) are skipped — transcribe those by hand/with an assistant.
PDFs that already have a transcript are skipped. If interrupted, it resumes from the last page.

    python ocr.py                 # all printed PDFs without text
    python ocr.py haberman        # only those with 'haberman' in the name
    python ocr.py --folder papers # only registered folders whose path contains "papers"
Then:  python index.py
"""
# Load the standard tools: argparse reads command-line options, re is for text patterns.
import argparse
import re

# numpy handles arrays (used for the page image), pymupdf opens and renders PDFs.
import numpy as np
import pymupdf

# Helpers from common.py: the transcript folder, the database connection, and PDF-finding functions.
from common import TRANSCRIPT_DIR, connect, file_stem, find_pdfs, matches_folder

# Render pages at 200 dots per inch. Enough for OCR to read the text, without making files too big.
DPI = 200
THRESHOLD = 30  # pages with fewer characters than this count as "textless"


# Returns the page numbers (starting at 1) that have almost no text layer.
def textless_pages(doc):
    # Loop over the pages, numbering them from 1. Keep a page number if its text is shorter than THRESHOLD.
    return [i for i, s in enumerate(doc, start=1) if len(s.get_text().strip()) < THRESHOLD]


# Decides if a PDF needs OCR: at least 3 textless pages, and at least 30% of all pages.
def needs_ocr(pages, textless):
    return textless >= max(3, 0.3 * pages)


# The main work. name_filter and folder are optional filters from the command line.
def main(name_filter="", folder=""):
    # Make the name filter lowercase so the match ignores case.
    name_filter = name_filter.lower()
    # PDFs already in the index and unchanged are not opened; the textless count comes from the index.
    # Read the index once and store each PDF's path -> (size, time changed, page count, textless count).
    indexed = {path: (size, mtime, pages, textless) for path, size, mtime, pages, textless in
               connect().execute("SELECT yol, boyut, degisme, sayfa, metinsiz_sayfa FROM kitap")}
    # candidates = PDFs that need OCR. opened = how many PDFs we had to open to check.
    candidates, opened = [], 0
    # Go through all registered PDFs in sorted order.
    for path, src in sorted(find_pdfs().items()):
        # p is the file path on disk.
        p = src.path
        # Skip notebook folders, PDFs that do not match the name filter, and PDFs outside the folder filter.
        if src.type == "notebook" or name_filter not in path.lower() or not matches_folder(src, folder):
            continue
        # Skip the PDF if its transcript file already exists.
        if (TRANSCRIPT_DIR / f"{file_stem(path)}.md").exists():
            continue
        # Get the file size and modified time from disk.
        st = p.stat()
        # Look up what the index knows about this PDF (None if it is not indexed yet).
        record = indexed.get(path)
        # If the file did not change since indexing (same size, same time), we may skip opening it.
        if record and record[0] == st.st_size and st.st_mtime <= record[1] + 1:
            # The +1 allows for small time differences. Skip it if the index says OCR is not needed.
            if not needs_ocr(record[2], record[3]):
                continue
        # Open the PDF for real and count it as checked.
        doc = pymupdf.open(p)
        opened += 1
        # Find the pages that have no text.
        empty = textless_pages(doc)
        # If enough pages are empty, add this PDF to the list to OCR.
        if needs_ocr(len(doc), len(empty)):
            candidates.append((path, p, empty))
    # Show how many PDFs were checked.
    print(f"{opened} PDFs checked (the others are in the index and unchanged).")

    # Show the list of PDFs that will be OCR'd, with how many textless pages each has.
    print(f"{len(candidates)} PDFs to OCR:")
    for path, _, empty in candidates:
        print(f"  {path} ({len(empty)} textless pages)")
    # Nothing to do, so stop here. This also avoids loading the slow OCR engine.
    if not candidates:
        return

    # Load the OCR engine only now, because it is slow to start. Use English, and the GPU if available.
    import easyocr
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    # Make sure the transcript folder exists.
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    # Process each PDF one by one.
    for path, p, empty in candidates:
        # The final transcript file, and the temporary "partial" file used while OCR is running.
        target = TRANSCRIPT_DIR / f"{file_stem(path)}.md"
        partial = target.with_suffix(".md.yarim")
        # done = page numbers already written in the partial file (for resuming after an interruption).
        done = set()
        if partial.exists():
            # The "Sayfa" (page) marker is kept: index.py parses it.
            # Find all "=== Sayfa N ===" lines in the partial file and collect the page numbers N.
            done = {int(n) for n in re.findall(r"^=== Sayfa (\d+) ===", partial.read_text(encoding="utf-8"), re.M)}
        # Open the PDF again for rendering the pages.
        doc = pymupdf.open(p)
        # Open the partial file in append mode, so new pages are added to the end.
        with open(partial, "a", encoding="utf-8") as f:
            # On a fresh start, write a comment line at the top saying where the text came from.
            if not done:
                f.write(f"<!-- OCR (easyocr, automatic): {path} -->\n")
            # Go through each textless page.
            for n in empty:
                # Skip pages already written before the interruption.
                if n in done:
                    continue
                # Draw the page as a grey image at 200 DPI. Grey makes OCR a bit more reliable.
                pix = doc[n - 1].get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
                # Turn the raw pixel bytes into a 2D array (height x width) that easyocr can read.
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                # Read the text on the image. detail=0 returns only text, paragraph=True joins nearby lines.
                lines = reader.readtext(img, detail=0, paragraph=True)
                # Write the page marker and the text, one line per detected line.
                f.write(f"\n=== Sayfa {n} ===\n" + "\n".join(lines) + "\n")
                # Save to disk right away, so the page is kept if the program stops.
                f.flush()
                # Print a progress message every 25 pages.
                if n % 25 == 0:
                    print(f"  {path}: page {n}/{len(doc)}", flush=True)
        # OCR of this PDF is finished: rename the partial file to the final transcript name.
        partial.replace(target)
        print(f"Done: {path} -> {target.name}", flush=True)


# This block runs only when the file is started directly (python ocr.py), not when it is imported.
if __name__ == "__main__":
    # Set up the command-line options.
    ap = argparse.ArgumentParser(description="OCR scanned PDFs")
    # Optional text to match in the PDF path.
    ap.add_argument("name", nargs="?", default="", help="only PDFs with this text in their index path")
    # Optional text to match in the registered folder path.
    ap.add_argument("--folder", default="", help="only registered folders whose path contains this text")
    # Read what the user typed.
    a = ap.parse_args()
    # Start the main work with those options.
    main(a.name, a.folder)
