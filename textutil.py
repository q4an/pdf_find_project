"""Pure text helpers (no heavy dependencies): section-aware chunking, noise detection, de-duplication."""
# hashlib makes the fingerprint (hash) of a text. re is for text patterns.
import hashlib
import re


def section_titles(toc, n_pages, depth=2):
    """Section title for each page (index 0 = page 1) from a PDF outline [(level, title, page)].

    Titles are joined as "Chapter > Section", keeping only the first `depth` levels, so chunks
    are split at chapter / section starts but not at every sub-sub-section.
    """
    # Sort the outline entries by page number. Python sort is stable, so the order within a page is kept.
    entries = sorted(toc, key=lambda e: e[2])  # stable: keeps document order within a page
    # stack = the current chapter/section path. titles = result list. k = next outline entry to look at.
    stack, titles, k = [], [], 0
    # Go through every page, starting at 1.
    for page in range(1, n_pages + 1):
        # Add every outline entry that starts on or before this page.
        while k < len(entries) and entries[k][2] <= page:
            level, title, _ = entries[k]
            # Remove older entries that are at the same level or deeper. A new chapter replaces the old one.
            while stack and stack[-1][0] >= level:
                stack.pop()
            # Add this entry to the end of the path.
            stack.append((level, title))
            k += 1
        # Join the titles in the path with " > ", using only the first `depth` levels.
        titles.append(" > ".join(t for _, t in stack[:depth]))
    # One title per page.
    return titles


def chunk(pages, titles, size, overlap):
    """[(page_no, text)] -> [(page_no, section, chunk_text)].

    A chunk never crosses a section boundary and is labelled with the page it starts on.
    """
    # groups = list of (section title, list of (word, page number)).
    groups = []  # [(section, [(word, page)])]
    # Go through each page together with its section title.
    for (no, text), title in zip(pages, titles):
        # Split the page into words, and remember which page each word came from.
        words = [(w, no) for w in text.split()]
        # If this page has the same section as the last group, add its words to that group.
        if groups and groups[-1][0] == title:
            groups[-1][1].extend(words)
        else:
            # New section: start a new group.
            groups.append((title, words))
    # How far to move forward each time. It is at least 1, so the loop always moves.
    step = max(size - overlap, 1)
    # out = final list of chunks.
    out = []
    # Go through each section group.
    for title, words in groups:
        # Cut the words into pieces of `size` words. Each new piece starts `step` words after the last one,
        # so neighboring pieces share `overlap` words.
        for i in range(0, max(len(words) - overlap, 1), step):
            piece = words[i:i + size]
            # Skip empty pieces. Otherwise save the first page number, the section and the joined text.
            if piece:
                out.append((piece[0][1], title, " ".join(w for w, _ in piece)))
    # Return all chunks.
    return out


# Pattern that matches the start of a table of contents, index, references or bibliography heading.
# \W* skips symbols before the heading, re.I ignores case. The Turkish forms are included too.
_HEADING = re.compile(r"^\W*(table of contents|contents|list of (figures|tables)|references|bibliography|"
                      r"i̇çindekiler|icindekiler|kaynakça|kaynakca)\b", re.I)
# Matches runs of dots like ". . . . ", which are typical in a table of contents.
_DOT_LEADERS = re.compile(r"(?:\.\s?){4,}")
# Matches typical reference-list marks: [12], p. 5, vol., or a year like 1999 or 2024.
_REF_MARKS = re.compile(r"\[\d+\]|\bpp?\.\s*\d|\bvol\.|\b(?:19|20)\d{2}\b", re.I)


def is_noise(text):
    """True for table-of-contents / reference-list chunks, which match many queries but rarely answer one."""
    # Look only at the first 120 characters for a heading.
    head = text[:120]
    # If it starts with a contents or references heading, it is noise.
    if _HEADING.match(head):
        return True
    # Three or more dot-leader runs also mean a table of contents, so it is noise.
    if len(_DOT_LEADERS.findall(text)) >= 3:
        return True
    # Count the words (at least 1, to avoid dividing by zero).
    words = max(len(text.split()), 1)
    # If 8% or more of the words are reference marks, it is probably a reference list, so it is noise.
    return len(_REF_MARKS.findall(text)) / words >= 0.08


def text_key(text):
    """Same text (ignoring case, spacing, punctuation) -> same key. Finds copies of one book."""
    # Lowercase the text, replace every run of symbols and spaces with one space, and trim the ends.
    # This way small differences in spacing or punctuation do not change the key.
    # Then make an MD5 hash of it. The same text always gives the same hash.
    return hashlib.md5(re.sub(r"\W+", " ", text.lower()).strip().encode("utf-8")).hexdigest()
