"""Settings and helpers shared by index.py, search.py and ocr.py.

Everything user-specific lives in settings.json (see settings.example.json).
Manage the source folders with resource.py.
"""
# Standard library tools: JSON for settings, SQLite for the index, namedtuple for small records, Path for file paths.
import json
import sqlite3
import sys
from collections import namedtuple
from pathlib import Path

# The folder this file is in. Every other path is built from it, so the project works from any folder.
ROOT = Path(__file__).resolve().parent
SETTINGS_PATH = ROOT / "settings.json"

# The three kinds of source a PDF can have.
TYPES = ("book", "paper", "notebook")  # notebook = handwritten notes, never OCR'd
# Default values used when settings.json is missing or does not set them.
DEFAULT_SETTINGS = {
    "chunk_words": 180,     # words per chunk
    "overlap_words": 40,    # words shared between consecutive chunks
    "resources": [],        # [{"path": ..., "prefix": ..., "type": ...}]
}

# Generated data lives next to the code. (Names kept so existing data keeps working.)
TEXT_DIR = ROOT / "metin"              # plain text of each PDF (page-marked)
# Text of scanned / handwritten PDFs: OCR output or a manual transcription.
# Same file name as in TEXT_DIR; if present it replaces the PDF's own text.
TRANSCRIPT_DIR = ROOT / "transkript"
# Folder for the database file.
DATA_DIR = ROOT / "veri"
# The SQLite database file that holds the whole index.
DB_PATH = DATA_DIR / "indeks.db"
PAGE_IMAGE_DIR = ROOT / "page_images"  # rendered result pages (search.py --image)

# A small record for one PDF: its full path, its type, and the registered folder it came from.
Source = namedtuple("Source", "path type folder")  # PDF path, type, registered folder

# On Windows the console may not print non-ASCII text. This makes stdout use UTF-8 when possible.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def load_settings():
    # Start from the defaults, then copy in whatever settings.json sets.
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_PATH.exists():
        settings.update(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
    return settings


def save_settings(settings):
    # Write settings back as pretty JSON, keeping non-English characters as they are.
    SETTINGS_PATH.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# Load the settings once when this module is imported, and keep the two chunk values handy.
SETTINGS = load_settings()
CHUNK_WORDS = SETTINGS["chunk_words"]
OVERLAP_WORDS = SETTINGS["overlap_words"]


def file_stem(rel_path):
    """Builds the TEXT_DIR / TRANSCRIPT_DIR file name from a relative PDF path in the index."""
    # Imported here, only when this function runs.
    import re
    # Turn the path into a safe file name: slashes become "__", and other odd characters become "_".
    stem = re.sub(r"[^\w\-. ]+", "_", rel_path.replace("\\", "/").replace("/", "__"))
    # Remove the ".pdf" ending from the name.
    stem = stem[:-4] if stem.lower().endswith(".pdf") else stem
    if len(stem) > 150:  # Windows 260-character path limit; short hash keeps it unique
        # Very long name: cut it to 140 characters and add a short hash of the full path, so two long names do not clash.
        import hashlib
        stem = stem[:140].rstrip(" .") + "_" + hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:8]
    return stem


def find_pdfs():
    """{index path: Source} — PDFs in all registered folders. Index paths use '/'."""
    resources = SETTINGS["resources"]
    # Stop with a message if no folder has been added yet.
    if not resources:
        sys.exit("No source folders registered. Add one with: python resource.py add <folder>")
    found = {}
    # Go through each registered folder.
    for r in resources:
        folder = Path(r["path"])
        # Skip a folder that is missing (for example an unplugged drive), but warn about it.
        if not folder.exists():
            print(f"Warning: folder not found, skipped: {folder}")
            continue
        # Look at every file below this folder and keep the ones ending in .pdf (any letter case).
        for p in folder.rglob("*"):
            if p.suffix.lower() == ".pdf":
                # Index key = prefix + path inside the folder, with "/" as separator.
                found[r["prefix"] + p.relative_to(folder).as_posix()] = Source(p, r["type"], folder)
    return found


def matches_folder(source, folder_filter):
    """True if the registered folder's path contains the given text (case-insensitive)."""
    # An empty filter matches everything. Otherwise compare in lower case.
    return folder_filter.lower() in str(source.folder).lower()


def connect():
    # Make sure the data folder exists, then open the database file (it is created if missing).
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    # Create the tables and the full text index if they do not exist yet.
    # Table and column names are Turkish on purpose: they keep the existing index.db valid.
    # FTS5 is SQLite's full text index, used for keyword search. The 'porter' step matches word
    # endings (e.g. "run" and "running"). content='parca' reuses the chunk text, so it is not stored twice.
    db.executescript("""
        CREATE TABLE IF NOT EXISTS kitap (          -- book
            id INTEGER PRIMARY KEY,
            yol TEXT UNIQUE,          -- index path ('/'-separated)
            boyut INTEGER, degisme REAL,           -- size, modification time
            baslik TEXT, yazar TEXT, sayfa INTEGER,  -- title, author, page count
            metinsiz_sayfa INTEGER,   -- pages with no extractable text (maybe scanned)
            tur TEXT DEFAULT 'book',  -- type: book | paper | notebook
            model TEXT                -- embedding model of its vectors ("" = no vectors)
        );
        CREATE TABLE IF NOT EXISTS parca (          -- chunk
            id INTEGER PRIMARY KEY,
            kitap_id INTEGER, sayfa INTEGER, metin TEXT,
            vektor BLOB,              -- float16 embedding vector
            bolum TEXT                -- section title ("Chapter > Section") from the PDF outline
        );
        CREATE INDEX IF NOT EXISTS parca_kitap ON parca(kitap_id);
        CREATE VIRTUAL TABLE IF NOT EXISTS parca_fts USING fts5(
            metin, content='parca', content_rowid='id', tokenize='porter unicode61'
        );
    """)
    # Migrations for databases created by older versions.
    # Each block adds a column only if it is missing, so old databases still work.
    if "tur" not in {c[1] for c in db.execute("PRAGMA table_info(kitap)")}:
        db.execute("ALTER TABLE kitap ADD COLUMN tur TEXT DEFAULT 'book'")
    if "model" not in {c[1] for c in db.execute("PRAGMA table_info(kitap)")}:
        db.execute("ALTER TABLE kitap ADD COLUMN model TEXT")
    if "bolum" not in {c[1] for c in db.execute("PRAGMA table_info(parca)")}:
        db.execute("ALTER TABLE parca ADD COLUMN bolum TEXT")
    # Older rows may use backslashes in paths. Change them to "/" so paths match on every system.
    db.execute("UPDATE kitap SET yol = replace(yol, '\\', '/') WHERE yol LIKE '%\\%'")
    # Save all the changes made above.
    db.commit()
    # Give the open connection back to the caller.
    return db
