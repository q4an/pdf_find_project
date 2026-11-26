"""Manages the source folders to scan (the "resources" list in settings.json).

    python resource.py add <folder> [<folder> ...] [--type book|paper|notebook]
    python resource.py add <folder> --prefix "Notes/"   # index prefix (single folder)
    python resource.py list                             # show registered folders
    python resource.py remove <folder> [...]            # remove folder(s)

Types: book (default), paper, notebook (handwritten notes: never OCR'd).
Only the folders registered here are scanned.
"""
import argparse
from pathlib import Path

from common import TYPES, load_settings, save_settings


def add(settings, paths, prefix, kind):
    registered = {r["path"] for r in settings["resources"]}
    for y in paths:
        p = Path(y).expanduser().resolve()
        if not p.is_dir():
            print(f"Not a folder, skipped: {y}")
            continue
        if str(p) in registered:
            print(f"Already registered: {p}")
            continue
        # The default prefix is "<folder name>/": it keeps index paths unique across folders.
        settings["resources"].append(
            {"path": str(p), "prefix": prefix if prefix is not None else p.name + "/", "type": kind})
        print(f"Added ({kind}): {p}")


def remove(settings, paths):
    for y in paths:
        p = str(Path(y).expanduser().resolve())
        before = len(settings["resources"])
        settings["resources"] = [r for r in settings["resources"] if r["path"] != p]
        print(f"{'Removed' if len(settings['resources']) < before else 'Not registered'}: {p}")


def main():
    ap = argparse.ArgumentParser(description="Manage source folders")
    ap.add_argument("command", choices=["add", "list", "remove"])
    ap.add_argument("ways", nargs="*", help="folder paths")
    ap.add_argument("--prefix", default=None, help="index path prefix (only with 'add' and a single folder)")
    ap.add_argument("--type", default="book", choices=TYPES, help="source type (default: book)")
    a = ap.parse_args()

    settings = load_settings()
    if a.command == "list":
        if not settings["resources"]:
            print("No folders registered.")
        for r in settings["resources"]:
            print(f"{r['path']}  (type: {r['type']}, prefix: {r['prefix']!r})")
        return
    if not a.ways:
        ap.error(f"'{a.command}' needs at least one folder path")
    if a.prefix is not None and (a.command != "add" or len(a.ways) != 1):
        ap.error("--prefix is only for the 'add' command with a single folder")
    if a.command == "add":
        add(settings, a.ways, a.prefix, a.type)
    else:
        remove(settings, a.ways)
    save_settings(settings)


if __name__ == "__main__":
    main()
