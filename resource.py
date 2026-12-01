"""Manages the source folders to scan (the "resources" list in settings.json).

    python resource.py add <folder> [<folder> ...] [--type book|paper|notebook]
    python resource.py add <folder> --prefix "Notes/"   # index prefix (single folder)
    python resource.py list                             # show registered folders
    python resource.py remove <folder> [...]            # remove folder(s)

Types: book (default), paper, notebook (handwritten notes: never OCR'd).
Only the folders registered here are scanned.
"""
# argparse reads the command-line options. Path is used to work with folder paths.
import argparse
from pathlib import Path

# TYPES is the list of allowed folder types. load_settings and save_settings read and write settings.json.
from common import TYPES, load_settings, save_settings


# Add folders to the settings. prefix and kind (the type) come from the command line.
def add(settings, paths, prefix, kind):
    # Make a set of the folder paths that are already registered, for quick checking.
    registered = {r["path"] for r in settings["resources"]}
    # Go through each folder the user typed.
    for y in paths:
        # Turn "~" into the home folder and make the path absolute, so the same folder always looks the same.
        p = Path(y).expanduser().resolve()
        # Skip it if it is not a folder (for example a typo or a file).
        if not p.is_dir():
            print(f"Not a folder, skipped: {y}")
            continue
        # Skip it if it is already in the list.
        if str(p) in registered:
            print(f"Already registered: {p}")
            continue
        # The default prefix is "<folder name>/": it keeps index paths unique across folders.
        # Add the folder to the list with its path, prefix and type.
        settings["resources"].append(
            {"path": str(p), "prefix": prefix if prefix is not None else p.name + "/", "type": kind})
        print(f"Added ({kind}): {p}")


# Remove folders from the settings.
def remove(settings, paths):
    # Go through each folder the user typed.
    for y in paths:
        # Make the path absolute the same way as when adding, so the two can match.
        p = str(Path(y).expanduser().resolve())
        # Remember how many folders there were before removing.
        before = len(settings["resources"])
        # Keep only the folders whose path is not the one to remove.
        settings["resources"] = [r for r in settings["resources"] if r["path"] != p]
        # If the list got shorter, the folder was removed. Otherwise it was not in the list.
        print(f"{'Removed' if len(settings['resources']) < before else 'Not registered'}: {p}")


# Read the command line and run the right command.
def main():
    # Set up the command-line options.
    ap = argparse.ArgumentParser(description="Manage source folders")
    # The command must be one of add, list or remove.
    ap.add_argument("command", choices=["add", "list", "remove"])
    # The folder paths (zero or more).
    ap.add_argument("ways", nargs="*", help="folder paths")
    # Optional prefix for the index paths. Only allowed with add and one folder.
    ap.add_argument("--prefix", default=None, help="index path prefix (only with 'add' and a single folder)")
    # Folder type. Default is book.
    ap.add_argument("--type", default="book", choices=TYPES, help="source type (default: book)")
    # Read what the user typed.
    a = ap.parse_args()

    # Load the current settings from settings.json.
    settings = load_settings()
    # The list command only shows the folders and then stops.
    if a.command == "list":
        # Tell the user if nothing is registered yet.
        if not settings["resources"]:
            print("No folders registered.")
        # Print each registered folder with its type and prefix.
        for r in settings["resources"]:
            print(f"{r['path']}  (type: {r['type']}, prefix: {r['prefix']!r})")
        return
    # add and remove need at least one folder. Stop with an error message if none was given.
    if not a.ways:
        ap.error(f"'{a.command}' needs at least one folder path")
    # --prefix is only valid for add with exactly one folder. Stop with an error otherwise.
    if a.prefix is not None and (a.command != "add" or len(a.ways) != 1):
        ap.error("--prefix is only for the 'add' command with a single folder")
    # Run add or remove.
    if a.command == "add":
        add(settings, a.ways, a.prefix, a.type)
    else:
        remove(settings, a.ways)
    # Save the changed list back to settings.json.
    save_settings(settings)


# Run main() only when this file is started directly (python resource.py), not when it is imported.
if __name__ == "__main__":
    main()
