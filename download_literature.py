"""Downloads the links in a literature list (markdown) as PDFs.

For each link: 1) the publisher's / arXiv's direct PDF address, 2) an open-access copy found on OpenAlex.
Paywalled articles cannot be downloaded; they are listed in the report.

    python download_literature.py <list.md> <target folder>
"""
# re is for text patterns, sys reads command-line arguments, time is for short pauses.
import re
import sys
import time
# Path makes it easy to work with file and folder paths.
from pathlib import Path

# requests sends web requests (to download pages and call OpenAlex).
import requests

# Browser-like headers. Some publisher sites block requests that do not look like a browser.
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/128.0 Safari/537.36",
      "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8"}

# Status text used when a download failed.
FAILED = "FAILED"


# Read the markdown list and return a list of (section, title, url) entries, without duplicates.
def read_entries(md):
    # section = current section name. entries = result list. seen = URLs already added.
    section, entries, seen = "", [], set()
    # Go through the file line by line.
    for line in md.read_text(encoding="utf-8").splitlines():
        # A line like "## 3. Some heading" starts a new section. Remember its number and name.
        if m := re.match(r"##\s+(\d+)\.\s*(.+)", line):
            section = f"{m.group(1)}. {m.group(2).strip()}"
        # A line like "- [Title](https://...)" is a link. Pull out the title and the address.
        elif m := re.match(r"-\s+\[(.+?)\]\((https?://[^)]+)\)", line):
            title, url = m.groups()
            # Make a simple key from the URL (no ?query, no #part, no trailing slash, lowercase).
            # This finds the same link even if it is written slightly differently.
            key = re.sub(r"[?#].*", "", url).rstrip("/").lower()
            # Skip the link if we already saw it, or if its title says it is an "alternate PDF".
            if key in seen or title.endswith("alternate PDF"):
                continue
            # Remember this link so it is not added again.
            seen.add(key)
            # Save the section, the short title (text before " — "), and the full URL.
            entries.append((section, title.split(" — ")[0].strip(), url))
    # Return all entries.
    return entries


# Given a web page link, guess the direct PDF link(s) for common publishers. If no rule matches, return the link as it is.
def candidate_urls(url):
    """Addresses that may be a direct PDF for the link."""
    # arXiv: turn an abs/html link into the pdf link.
    if m := re.search(r"ar(?:xiv|5iv)[^/]*\.org/(?:abs|pdf|html)/([\w.]+?)(?:v\d+)?(?:\.pdf)?$", url):
        return [f"https://arxiv.org/pdf/{m.group(1)}"]
    # Springer: build the content/pdf link from the DOI (the 10.xxxx part).
    if m := re.search(r"link\.springer\.com/(?:article|content/pdf)/(10\.[^?#]+?)(?:\.pdf)?$", url):
        return [f"https://link.springer.com/content/pdf/{m.group(1)}.pdf"]
    # IOP Science: add /pdf to the end of the article link.
    if m := re.search(r"iopscience\.iop\.org/article/(10\.[^?#]+)", url):
        return [f"https://iopscience.iop.org/article/{m.group(1)}/pdf"]
    # Wiley: use the "pdfdirect" address, which gives the file directly.
    if m := re.search(r"onlinelibrary\.wiley\.com/doi/(10\.[^?#]+)", url):
        return [f"https://onlinelibrary.wiley.com/doi/pdfdirect/{m.group(1)}"]
    # PubMed Central (PMC) id: use Europe PMC with pdf=render, which returns the PDF.
    if m := re.search(r"(PMC\d+)", url):
        return [f"https://europepmc.org/articles/{m.group(1)}?pdf=render"]
    # ScienceDirect: use the PII code to build the PDF download link.
    if m := re.search(r"sciencedirect\.com/science/article/(?:abs/)?pii/(\w+)", url):
        return [f"https://www.sciencedirect.com/science/article/pii/{m.group(1)}/pdfft?isDTMRedir=true&download=true"]
    # No known publisher: just try the link itself.
    return [url]


# Look up a paper on OpenAlex (a free database) by DOI or by title. Return open-access PDF links and the DOI.
def openalex_search(title, url):
    """Looks the work up on OpenAlex by title (or DOI) and returns open-access PDF addresses."""
    # addresses = PDF links found. doi = the DOI, if we have one.
    addresses, doi = [], None
    # If the URL contains a DOI (10.xxxx/...), take it. ".pdf" at the end is removed.
    if m := re.search(r"(10\.\d{4,}/[^?#\s]+)", url):
        doi = m.group(1).removesuffix(".pdf")
    # Network calls can fail, so wrap them. A failure just means no results.
    try:
        if doi:
            # Ask OpenAlex for this exact DOI. Put the single result in a list (or an empty list if not found).
            r = requests.get(f"https://api.openalex.org/works/doi:{doi}", timeout=30)
            works = [r.json()] if r.ok else []
        else:
            # No DOI: search by title and take up to 3 results.
            r = requests.get("https://api.openalex.org/works",
                             params={"search": title, "per-page": 3}, timeout=30)
            works = r.json().get("results", []) if r.ok else []
        # Check each result one by one.
        for w in works:
            # Skip results with no title.
            if not w or not w.get("title"):
                continue
            # does the title really match (first words)
            # Take the first 6 words of the OpenAlex title and of our title (lowercase, no punctuation).
            a = re.sub(r"\W+", " ", w["title"].lower()).split()[:6]
            b = re.sub(r"\W+", " ", title.lower()).split()[:6]
            # Without a DOI, the first words must share at least 4 words. Otherwise it is probably a different paper.
            if not doi and len(set(a) & set(b)) < 4:
                continue
            # Collect PDF links from the best open-access location and from all other locations.
            for loc in [w.get("best_oa_location")] + (w.get("locations") or []):
                if loc and loc.get("pdf_url"):
                    addresses.append(loc["pdf_url"])
            # If we did not have a DOI, take the DOI from OpenAlex's ids (the "https://doi.org/" part is removed).
            for k, v in (w.get("ids") or {}).items():
                if k == "doi" and not doi:
                    doi = v.replace("https://doi.org/", "")
            # We found a matching paper, so stop looking at other results.
            break
    except Exception:
        # Any error here is ignored, so the rest of the program keeps going.
        pass
    # Remove duplicate links but keep their order. Return the links and the DOI.
    return list(dict.fromkeys(addresses)), doi


# Try to download one address and save it to target. Return True if it really is a PDF.
def download_pdf(address, target):
    try:
        # Download the page. Follow redirects, because many links redirect to the file.
        r = requests.get(address, headers=UA, timeout=60, allow_redirects=True)
        # Check the response is OK and starts with "%PDF-". That is how every real PDF file starts.
        # This catches web pages that look like PDFs but are not.
        if r.ok and r.content[:5] == b"%PDF-":
            target.write_bytes(r.content)
            return True
    except Exception:
        # Network error: ignore it and report failure.
        pass
    return False


# Make a safe file name like "03 - Title.pdf" from the number and title.
def file_name(no, title):
    # Replace characters that are not allowed in file names (< > : " / \ | ? *) with a space.
    clean = re.sub(r'[<>:"/\\|?*]+', " ", title)
    # Squeeze runs of spaces into one, remove spaces at the ends, and keep at most 110 characters.
    clean = re.sub(r"\s+", " ", clean).strip()[:110]
    # The number is written with 2 digits, like 01, 02, ... 10.
    return f"{no:02d} - {clean}.pdf"


# Run the whole job: read the list, download each entry, and write the report.
def main():
    # The first command-line argument is the list file, the second is the target folder.
    list_file, target_folder = Path(sys.argv[1]), Path(sys.argv[2])
    # Create the target folder if it does not exist yet.
    target_folder.mkdir(parents=True, exist_ok=True)
    # Read all the unique entries from the list file.
    entries = read_entries(list_file)
    print(f"{len(entries)} unique links found.\n", flush=True)

    # report = one row per entry, with its result. Filled in as we go.
    report = []
    # Go through the entries. The number starts at 1.
    for no, (section, title, url) in enumerate(entries, 1):
        # Make a sub-folder for the section. Slashes are replaced so the name is a valid folder name.
        sub = target_folder / section.replace("/", "-")
        sub.mkdir(exist_ok=True)
        # The file name for this entry.
        target = sub / file_name(no, title)
        # If the file is already there, do not download it again.
        if target.exists():
            report.append((no, section, title, url, "already exists", ""))
            continue
        # source = the address that worked (empty if none did).
        source = ""
        # First try the direct publisher / arXiv addresses.
        for a in candidate_urls(url):
            if download_pdf(a, target):
                source = a
                break
        # doi is only needed for the report, so start with None.
        doi = None
        # If the direct download failed, look for an open-access copy on OpenAlex.
        if not source:
            oa, doi = openalex_search(title, url)
            for a in oa:
                if download_pdf(a, target):
                    source = a
                    break
            # Wait a little between OpenAlex calls, to be polite to the server.
            time.sleep(0.3)
        # Set the status and print a line for this entry.
        status = "downloaded" if source else FAILED
        print(f"[{no:02d}] {status:13} {title[:80]}" + (f"\n      <- {source}" if source else ""), flush=True)
        # Save the result. If there is no source but there is a DOI, the report gets a doi.org link instead.
        report.append((no, section, title, url, status, source or (f"https://doi.org/{doi}" if doi else "")))

    # Path of the report file in the target folder.
    report_path = target_folder / "DOWNLOAD REPORT.md"
    # Write the report in UTF-8 (so Turkish and other special letters are kept).
    with open(report_path, "w", encoding="utf-8") as f:
        # Heading and the name of the source list.
        f.write(f"# Literature survey — download report\n\nSource list: `{list_file.name}`\n\n")
        # ok = entries that were downloaded (or already there). Write the count.
        ok = [r for r in report if r[4] != FAILED]
        f.write(f"{len(ok)}/{len(report)} sources are in the folder as PDFs.\n\n")
        # Section for the failed entries, with a short explanation of what to do next.
        f.write("## Not downloaded (subscription required / web page only)\n\n"
                "Open them from an institutional network (university VPN / library proxy) and save the PDF "
                "in this folder under the same number.\n\n")
        # Write one line for each failed entry, with its link and section.
        for no, section, title, url, status, extra in report:
            if status == FAILED:
                f.write(f"- **{no:02d}** [{title}]({url}) — _{section}_" + (f" — {extra}" if extra else "") + "\n")
        # Section for the entries that were downloaded.
        f.write("\n## Downloaded\n\n")
        # Write one line for each downloaded entry, with the source it came from.
        for no, section, title, url, status, extra in report:
            if status != FAILED:
                f.write(f"- **{no:02d}** {title} — _{section}_ — source: {extra or status}\n")
    # Tell the user where the report is.
    print(f"\nReport: {report_path}")


# Run main() only when this file is started directly, not when it is imported.
if __name__ == "__main__":
    # Make sure printing non-English text (like Turkish letters) works on Windows consoles.
    sys.stdout.reconfigure(encoding="utf-8")
    main()
