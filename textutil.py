"""Pure text helpers (no heavy dependencies): section-aware chunking, noise detection, de-duplication."""
import hashlib
import re


def section_titles(toc, n_pages, depth=2):
    """Section title for each page (index 0 = page 1) from a PDF outline [(level, title, page)].

    Titles are joined as "Chapter > Section", keeping only the first `depth` levels, so chunks
    are split at chapter / section starts but not at every sub-sub-section.
    """
    entries = sorted(toc, key=lambda e: e[2])  # stable: keeps document order within a page
    stack, titles, k = [], [], 0
    for page in range(1, n_pages + 1):
        while k < len(entries) and entries[k][2] <= page:
            level, title, _ = entries[k]
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            k += 1
        titles.append(" > ".join(t for _, t in stack[:depth]))
    return titles


def chunk(pages, titles, size, overlap):
    """[(page_no, text)] -> [(page_no, section, chunk_text)].

    A chunk never crosses a section boundary and is labelled with the page it starts on.
    """
    groups = []  # [(section, [(word, page)])]
    for (no, text), title in zip(pages, titles):
        words = [(w, no) for w in text.split()]
        if groups and groups[-1][0] == title:
            groups[-1][1].extend(words)
        else:
            groups.append((title, words))
    step = max(size - overlap, 1)
    out = []
    for title, words in groups:
        for i in range(0, max(len(words) - overlap, 1), step):
            piece = words[i:i + size]
            if piece:
                out.append((piece[0][1], title, " ".join(w for w, _ in piece)))
    return out


_HEADING = re.compile(r"^\W*(table of contents|contents|list of (figures|tables)|references|bibliography|"
                      r"i̇çindekiler|icindekiler|kaynakça|kaynakca)\b", re.I)
_DOT_LEADERS = re.compile(r"(?:\.\s?){4,}")
_REF_MARKS = re.compile(r"\[\d+\]|\bpp?\.\s*\d|\bvol\.|\b(?:19|20)\d{2}\b", re.I)


def is_noise(text):
    """True for table-of-contents / reference-list chunks, which match many queries but rarely answer one."""
    head = text[:120]
    if _HEADING.match(head):
        return True
    if len(_DOT_LEADERS.findall(text)) >= 3:
        return True
    words = max(len(text.split()), 1)
    return len(_REF_MARKS.findall(text)) / words >= 0.08


def text_key(text):
    """Same text (ignoring case, spacing, punctuation) -> same key. Finds copies of one book."""
    return hashlib.md5(re.sub(r"\W+", " ", text.lower()).strip().encode("utf-8")).hexdigest()
