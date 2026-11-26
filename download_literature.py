"""Downloads the links in a literature list (markdown) as PDFs.

For each link: 1) the publisher's / arXiv's direct PDF address, 2) an open-access copy found on OpenAlex.
Paywalled articles cannot be downloaded; they are listed in the report.

    python download_literature.py <list.md> <target folder>
"""
import re
import sys
import time
from pathlib import Path

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/128.0 Safari/537.36",
      "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8"}

FAILED = "FAILED"


def read_entries(md):
    section, entries, seen = "", [], set()
    for line in md.read_text(encoding="utf-8").splitlines():
        if m := re.match(r"##\s+(\d+)\.\s*(.+)", line):
            section = f"{m.group(1)}. {m.group(2).strip()}"
        elif m := re.match(r"-\s+\[(.+?)\]\((https?://[^)]+)\)", line):
            title, url = m.groups()
            key = re.sub(r"[?#].*", "", url).rstrip("/").lower()
            if key in seen or title.endswith("alternate PDF"):
                continue
            seen.add(key)
            entries.append((section, title.split(" — ")[0].strip(), url))
    return entries


def candidate_urls(url):
    """Addresses that may be a direct PDF for the link."""
    if m := re.search(r"ar(?:xiv|5iv)[^/]*\.org/(?:abs|pdf|html)/([\w.]+?)(?:v\d+)?(?:\.pdf)?$", url):
        return [f"https://arxiv.org/pdf/{m.group(1)}"]
    if m := re.search(r"link\.springer\.com/(?:article|content/pdf)/(10\.[^?#]+?)(?:\.pdf)?$", url):
        return [f"https://link.springer.com/content/pdf/{m.group(1)}.pdf"]
    if m := re.search(r"iopscience\.iop\.org/article/(10\.[^?#]+)", url):
        return [f"https://iopscience.iop.org/article/{m.group(1)}/pdf"]
    if m := re.search(r"onlinelibrary\.wiley\.com/doi/(10\.[^?#]+)", url):
        return [f"https://onlinelibrary.wiley.com/doi/pdfdirect/{m.group(1)}"]
    if m := re.search(r"(PMC\d+)", url):
        return [f"https://europepmc.org/articles/{m.group(1)}?pdf=render"]
    if m := re.search(r"sciencedirect\.com/science/article/(?:abs/)?pii/(\w+)", url):
        return [f"https://www.sciencedirect.com/science/article/pii/{m.group(1)}/pdfft?isDTMRedir=true&download=true"]
    return [url]


def openalex_search(title, url):
    """Looks the work up on OpenAlex by title (or DOI) and returns open-access PDF addresses."""
    addresses, doi = [], None
    if m := re.search(r"(10\.\d{4,}/[^?#\s]+)", url):
        doi = m.group(1).removesuffix(".pdf")
    try:
        if doi:
            r = requests.get(f"https://api.openalex.org/works/doi:{doi}", timeout=30)
            works = [r.json()] if r.ok else []
        else:
            r = requests.get("https://api.openalex.org/works",
                             params={"search": title, "per-page": 3}, timeout=30)
            works = r.json().get("results", []) if r.ok else []
        for w in works:
            if not w or not w.get("title"):
                continue
            # does the title really match (first words)
            a = re.sub(r"\W+", " ", w["title"].lower()).split()[:6]
            b = re.sub(r"\W+", " ", title.lower()).split()[:6]
            if not doi and len(set(a) & set(b)) < 4:
                continue
            for loc in [w.get("best_oa_location")] + (w.get("locations") or []):
                if loc and loc.get("pdf_url"):
                    addresses.append(loc["pdf_url"])
            for k, v in (w.get("ids") or {}).items():
                if k == "doi" and not doi:
                    doi = v.replace("https://doi.org/", "")
            break
    except Exception:
        pass
    return list(dict.fromkeys(addresses)), doi


def download_pdf(address, target):
    try:
        r = requests.get(address, headers=UA, timeout=60, allow_redirects=True)
        if r.ok and r.content[:5] == b"%PDF-":
            target.write_bytes(r.content)
            return True
    except Exception:
        pass
    return False


def file_name(no, title):
    clean = re.sub(r'[<>:"/\\|?*]+', " ", title)
    clean = re.sub(r"\s+", " ", clean).strip()[:110]
    return f"{no:02d} - {clean}.pdf"


def main():
    list_file, target_folder = Path(sys.argv[1]), Path(sys.argv[2])
    target_folder.mkdir(parents=True, exist_ok=True)
    entries = read_entries(list_file)
    print(f"{len(entries)} unique links found.\n", flush=True)

    report = []
    for no, (section, title, url) in enumerate(entries, 1):
        sub = target_folder / section.replace("/", "-")
        sub.mkdir(exist_ok=True)
        target = sub / file_name(no, title)
        if target.exists():
            report.append((no, section, title, url, "already exists", ""))
            continue
        source = ""
        for a in candidate_urls(url):
            if download_pdf(a, target):
                source = a
                break
        doi = None
        if not source:
            oa, doi = openalex_search(title, url)
            for a in oa:
                if download_pdf(a, target):
                    source = a
                    break
            time.sleep(0.3)
        status = "downloaded" if source else FAILED
        print(f"[{no:02d}] {status:13} {title[:80]}" + (f"\n      <- {source}" if source else ""), flush=True)
        report.append((no, section, title, url, status, source or (f"https://doi.org/{doi}" if doi else "")))

    report_path = target_folder / "DOWNLOAD REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Literature survey — download report\n\nSource list: `{list_file.name}`\n\n")
        ok = [r for r in report if r[4] != FAILED]
        f.write(f"{len(ok)}/{len(report)} sources are in the folder as PDFs.\n\n")
        f.write("## Not downloaded (subscription required / web page only)\n\n"
                "Open them from an institutional network (university VPN / library proxy) and save the PDF "
                "in this folder under the same number.\n\n")
        for no, section, title, url, status, extra in report:
            if status == FAILED:
                f.write(f"- **{no:02d}** [{title}]({url}) — _{section}_" + (f" — {extra}" if extra else "") + "\n")
        f.write("\n## Downloaded\n\n")
        for no, section, title, url, status, extra in report:
            if status != FAILED:
                f.write(f"- **{no:02d}** {title} — _{section}_ — source: {extra or status}\n")
    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
