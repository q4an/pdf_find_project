"""One command after adding new sources: OCR new scanned PDFs first, then update the index.

Only new / changed PDFs are looked at; files already processed are not scanned again.
    python update.py
    python update.py --folder papers   # only registered folders whose path contains "papers"
"""
import argparse

import index
import ocr

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="OCR new scanned PDFs, then update the index")
    ap.add_argument("--folder", default="", help="only registered folders whose path contains this text")
    a = ap.parse_args()
    print("== 1/2 OCR (new scanned PDFs only) ==")
    ocr.main(folder=a.folder)
    print("\n== 2/2 Index ==")
    index.main(a.folder)
