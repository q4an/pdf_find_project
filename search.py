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
import argparse
import re

import embedder
from common import PAGE_IMAGE_DIR, TYPES, connect, file_stem
from textutil import is_noise, text_key

RRF_K = 60            # reciprocal rank fusion constant
NOISE_PENALTY = 0.3   # score multiplier for table-of-contents / reference-list chunks


def keyword_search(db, query, book_filter, type_filter, limit):
    words = re.findall(r"\w+", query)
    if not words:
        return []
    fts = " OR ".join(f'"{w}"' for w in words)
    sql = """SELECT p.id FROM parca_fts f JOIN parca p ON p.id = f.rowid
             JOIN kitap k ON k.id = p.kitap_id
             WHERE parca_fts MATCH ? AND k.yol LIKE ? AND k.tur LIKE ? ORDER BY bm25(parca_fts) LIMIT ?"""
    return [r[0] for r in db.execute(sql, (fts, book_filter, type_filter, limit))]


def semantic_search(db, query, book_filter, type_filter, limit):
    import numpy as np
    # Only vectors made with the current model are comparable with the query vector.
    rows = db.execute(
        """SELECT p.id, p.vektor FROM parca p JOIN kitap k ON k.id = p.kitap_id
           WHERE k.yol LIKE ? AND k.tur LIKE ? AND k.model = ? AND p.vektor IS NOT NULL""",
        (book_filter, type_filter, embedder.NAME)
    ).fetchall()
    if not rows:
        return []
    ids = np.array([r[0] for r in rows])
    M = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).reshape(len(rows), -1)
    q = np.asarray(embedder.embed_query(query), dtype=np.float32)
    scores = M.astype(np.float32) @ q
    best = np.argsort(-scores)[:limit]
    return [int(ids[i]) for i in best]


def page_image(index_path, page):
    """Renders one PDF page to PAGE_IMAGE_DIR and returns the PNG path (formulas stay readable)."""
    import pymupdf
    from common import find_pdfs
    target = PAGE_IMAGE_DIR / f"{file_stem(index_path)}__p{page}.png"
    if not target.exists():
        src = find_pdfs().get(index_path)
        if src is None:
            return None
        PAGE_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        pymupdf.open(src.path)[page - 1].get_pixmap(dpi=150).save(target)
    return target


def main():
    ap = argparse.ArgumentParser(description="Search the indexed PDFs")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=8, help="number of results (default 8)")
    ap.add_argument("--book", default="", help="filter by a phrase in the file path")
    ap.add_argument("--type", default="", choices=["", *TYPES], help="only this source type")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--semantic", action="store_true", help="semantic search only")
    group.add_argument("--keyword", action="store_true", help="keyword search only")
    ap.add_argument("--long", action="store_true", help="show the whole chunk")
    ap.add_argument("--include-noise", action="store_true",
                    help="do not push down table-of-contents / reference-list chunks")
    ap.add_argument("--image", action="store_true", help="save each result page as PNG and print its path")
    a = ap.parse_args()

    db = connect()
    book_filter = f"%{a.book}%"
    type_filter = a.type or "%"
    pool = a.k * 4
    ranked_lists = []
    if not a.keyword:
        if not embedder.NAME:
            raise SystemExit("No embedding model yet: fill in embedder.py first.")
        ranked_lists.append(semantic_search(db, a.query, book_filter, type_filter, pool))
    if not a.semantic:
        ranked_lists.append(keyword_search(db, a.query, book_filter, type_filter, pool))

    # Reciprocal rank fusion: chunks ranked high in both lists come first.
    score = {}
    for ranked in ranked_lists:
        for rank, pid in enumerate(ranked):
            score[pid] = score.get(pid, 0) + 1 / (RRF_K + rank)

    rows = {}
    for pid in score:
        rows[pid] = db.execute(
            """SELECT k.yol, k.baslik, p.sayfa, p.metin, p.bolum FROM parca p JOIN kitap k ON k.id = p.kitap_id
               WHERE p.id = ?""", (pid,)).fetchone()
        if not a.include_noise and is_noise(rows[pid][3]):
            score[pid] *= NOISE_PENALTY

    # Keep the best-scoring copy of each identical chunk; remember where the other copies are.
    chosen, copies = [], {}
    for pid in sorted(score, key=score.get, reverse=True):
        key = text_key(rows[pid][3])
        if key in copies:
            copies[key].append(rows[pid][0])
            continue
        copies[key] = []
        chosen.append(pid)
    chosen = chosen[:a.k]

    if not chosen:
        print("No results found.")
        return
    for n, pid in enumerate(chosen, 1):
        path, title, page, text, section = rows[pid]
        if not a.long and len(text) > 600:
            text = text[:600] + " …"
        print(f"\n[{n}] {path} — PDF p. {page}\n    ({title})")
        if section:
            print(f"    § {section}")
        for other in copies[text_key(rows[pid][3])]:
            print(f"    also in: {other}")
        if a.image:
            img = page_image(path, page)
            print(f"    image: {img}" if img else "    image: PDF not found in registered folders")
        print(text)


if __name__ == "__main__":
    main()
