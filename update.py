"""One command after adding new sources: OCR new scanned PDFs first, then update the index.

Only new / changed PDFs are looked at; files already processed are not scanned again.
    python update.py
    python update.py --folder papers   # only registered folders whose path contains "papers"
"""
# Standard library tool for reading command line options.
import argparse

# index.py adds the PDFs to the search index.
import index
# ocr.py reads scanned PDFs (images of pages) and turns them into text.
import ocr

# This block runs only when update.py is started directly (python update.py), not when it is imported.
if __name__ == "__main__":
    # Set up the command line options. The description is shown with --help.
    ap = argparse.ArgumentParser(description="OCR new scanned PDFs, then update the index")
    # --folder: optional text to limit which registered folders are handled.
    ap.add_argument("--folder", default="", help="only registered folders whose path contains this text")
    # Read what the user typed.
    a = ap.parse_args()
    # Step 1: OCR the new scanned PDFs. This runs first, so the index gets the text.
    print("== 1/2 OCR (new scanned PDFs only) ==")
    ocr.main(folder=a.folder)
    # Step 2: add the PDFs (with their OCR text) to the index.
    print("\n== 2/2 Index ==")
    index.main(a.folder)
