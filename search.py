"""Hybrid (semantic + keyword) search over the indexed PDFs.

Examples:
    python search.py "how to compute the normal form at a Hopf bifurcation"
    python search.py "center manifold reduction for PDEs" -k 15
    python search.py "Lyapunov-Schmidt" --book golubitsky
    python search.py "Turing instability" --keyword      # keyword search only
    python search.py "heat equation" --type paper        # only papers (book | paper | notebook)
    python search.py "Green's function" --image          # also save each result page as PNG

Table-of-contents and reference-list chunks are pushed down (--include-noise keeps them as is).
Identical chunks from copies of the same book are shown once.
"""
# Standard library tools: command line arguments and regular expressions.
import argparse
import re

# embedder.py turns the search query into a vector.
import embedder
# Settings and helpers from common.py.
from common import PAGE_IMAGE_DIR, TYPES, connect, file_stem
# Helpers from textutil.py: detect table-of-contents / reference-list chunks, and make a key for comparing texts.
from textutil import is_noise, text_key

# Constant for reciprocal rank fusion (RRF): a chunk at rank r gets 1 / (RRF_K + r). Bigger RRF_K makes rank differences matter less.
RRF_K = 60            # reciprocal rank fusion constant
# Score multiplier for noise chunks. 0.3 means their score is cut to 30%, so they drop down the list.
NOISE_PENALTY = 0.3   # score multiplier for table-of-contents / reference-list chunks


def keyword_search(db, query, book_filter, type_filter, limit):
    # Split the query into words. Letters, digits and "_" count as word characters.
    words = re.findall(r"\w+", query)
    # No words (for example, only punctuation): nothing to search for.
    if not words:
        return []
    # Build an FTS query: each word in quotes, joined with OR. Any chunk with at least one word can match.
    fts = " OR ".join(f'"{w}"' for w in words)
    # Find matching chunks in the FTS index, then join to the book table for the path and type filters.
    # ORDER BY bm25(...) sorts by BM25 score, a standard relevance score. Lower bm25 means a better match in SQLite.
    sql = """SELECT p.id FROM parca_fts f JOIN parca p ON p.id = f.rowid
             JOIN kitap k ON k.id = p.kitap_id
             WHERE parca_fts MATCH ? AND k.yol LIKE ? AND k.tur LIKE ? ORDER BY bm25(parca_fts) LIMIT ?"""
    # Return just the chunk ids, in ranked order.
    return [r[0] for r in db.execute(sql, (fts, book_filter, type_filter, limit))]


def semantic_search(db, query, book_filter, type_filter, limit):
    # Imported here, only when this function runs.
    import numpy as np
    # Only vectors made with the current model are comparable with the query vector.
    # So only chunks whose book was embedded with embedder.NAME are loaded.
    rows = db.execute(
        """SELECT p.id, p.vektor FROM parca p JOIN kitap k ON k.id = p.kitap_id
           WHERE k.yol LIKE ? AND k.tur LIKE ? AND k.model = ? AND p.vektor IS NOT NULL""",
        (book_filter, type_filter, embedder.NAME)
    ).fetchall()
    # Nothing to compare against.
    if not rows:
        return []
    # Array of chunk ids.
    ids = np.array([r[0] for r in rows])
    # Stack all stored vectors into one matrix, one row per chunk. Stored as float16, so read them back as that type.
    M = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).reshape(len(rows), -1)
    # Turn the query into a vector too, as float32 (a little more precise for the math).
    q = np.asarray(embedder.embed_query(query), dtype=np.float32)
    # Similarity score for every chunk: a dot product with the query vector. Bigger means more similar.
    scores = M.astype(np.float32) @ q
    # Sort by score (highest first) and keep the best "limit" positions. The minus sign makes it sort high to low.
    best = np.argsort(-scores)[:limit]
    # Return the chunk ids in that order.
    return [int(ids[i]) for i in best]


def page_image(index_path, page):
    """Renders one PDF page to PAGE_IMAGE_DIR and returns the PNG path (formulas stay readable)."""
    # Imported here, only when this function runs.
    import pymupdf
    from common import find_pdfs
    # Name of the PNG file for this page, for example "<book>__p12.png".
    target = PAGE_IMAGE_DIR / f"{file_stem(index_path)}__p{page}.png"
    # Only make the image if it does not exist yet, so it is not rendered again.
    if not target.exists():
        # Find the PDF's real location. If it is not found, return None.
        src = find_pdfs().get(index_path)
        if src is None:
            return None
        # Make sure the image folder exists, then render the page at 150 dpi and save it as PNG.
        # Page numbers here start at 1, so subtract 1 for the list index.
        PAGE_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        pymupdf.open(src.path)[page - 1].get_pixmap(dpi=150).save(target)
    return target


def main():
    # Set up the command line options. The description is shown with --help.
    ap = argparse.ArgumentParser(description="Search the indexed PDFs")
    # The search text (required).
    ap.add_argument("query")
    # -k: how many results to show (default 8).
    ap.add_argument("-k", type=int, default=8, help="number of results (default 8)")
    # --book: keep only books whose path contains this text.
    ap.add_argument("--book", default="", help="filter by a phrase in the file path")
    # --type: keep only one source type. Empty means all types.
    ap.add_argument("--type", default="", choices=["", *TYPES], help="only this source type")
    # The two options below cannot be used together: pick semantic only, or keyword only.
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--semantic", action="store_true", help="semantic search only")
    group.add_argument("--keyword", action="store_true", help="keyword search only")
    # Output options.
    ap.add_argument("--long", action="store_true", help="show the whole chunk")
    ap.add_argument("--include-noise", action="store_true",
                    help="do not push down table-of-contents / reference-list chunks")
    ap.add_argument("--image", action="store_true", help="save each result page as PNG and print its path")
    # Read what the user typed.
    a = ap.parse_args()

    # Open the database. Turn the path filter into a LIKE pattern, for example "%golubitsky%".
    db = connect()
    book_filter = f"%{a.book}%"
    # No type given: "%" matches any type.
    type_filter = a.type or "%"
    # Each search method fetches k * 4 candidates, so fusion has enough to choose from.
    pool = a.k * 4
    # Will hold one ranked list per search method.
    ranked_lists = []
    # Semantic search runs unless --keyword was given. It needs an embedding model.
    if not a.keyword:
        if not embedder.NAME:
            raise SystemExit("No embedding model yet: fill in embedder.py first.")
        ranked_lists.append(semantic_search(db, a.query, book_filter, type_filter, pool))
    # Keyword search runs unless --semantic was given.
    if not a.semantic:
        ranked_lists.append(keyword_search(db, a.query, book_filter, type_filter, pool))

    # Reciprocal rank fusion: chunks ranked high in both lists come first.
    # Each list adds 1 / (RRF_K + rank) to a chunk's score. Rank starts at 0 (best). A chunk found in both lists gets two additions.
    score = {}
    for ranked in ranked_lists:
        for rank, pid in enumerate(ranked):
            score[pid] = score.get(pid, 0) + 1 / (RRF_K + rank)

    # For each candidate, load its book path, title, page, text and section.
    rows = {}
    for pid in score:
        rows[pid] = db.execute(
            """SELECT k.yol, k.baslik, p.sayfa, p.metin, p.bolum FROM parca p JOIN kitap k ON k.id = p.kitap_id
               WHERE p.id = ?""", (pid,)).fetchone()
        # Push noise chunks (table of contents, reference list) down, unless --include-noise was given.
        if not a.include_noise and is_noise(rows[pid][3]):
            score[pid] *= NOISE_PENALTY

    # Keep the best-scoring copy of each identical chunk; remember where the other copies are.
    # "chosen" is the list of chunk ids to show. "copies" maps a text key to the paths of the duplicate copies.
    chosen, copies = [], {}
    # Go through candidates from best score to worst.
    for pid in sorted(score, key=score.get, reverse=True):
        key = text_key(rows[pid][3])
        # This text was already chosen: store this copy's path, and skip it.
        if key in copies:
            copies[key].append(rows[pid][0])
            continue
        # New text: start an empty copies list for it, and choose it.
        copies[key] = []
        chosen.append(pid)
    # Keep only the top k results.
    chosen = chosen[:a.k]

    # Nothing found: say so and stop.
    if not chosen:
        print("No results found.")
        return
    # Print each result with a number, its path, PDF page and book title.
    for n, pid in enumerate(chosen, 1):
        path, title, page, text, section = rows[pid]
        # Cut long text to 600 characters, unless --long was given.
        if not a.long and len(text) > 600:
            text = text[:600] + " …"
        print(f"\n[{n}] {path} — PDF p. {page}\n    ({title})")
        # Show the chapter/section line if there is one.
        if section:
            print(f"    § {section}")
        # List the other books that contain this same text.
        for other in copies[text_key(rows[pid][3])]:
            print(f"    also in: {other}")
        # With --image, render this page to a PNG and print where it was saved.
        if a.image:
            img = page_image(path, page)
            print(f"    image: {img}" if img else "    image: PDF not found in registered folders")
        # The text itself.
        print(text)


# This block runs only when search.py is started directly, not when it is imported.
if __name__ == "__main__":
    main()
