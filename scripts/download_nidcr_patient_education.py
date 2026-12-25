"""Download patient-facing oral-health education pages from NIDCR.

NIDCR states that most website information is public domain unless otherwise noted.
The downloader stores the original HTML separately and converts the main article text
to Markdown while retaining the source URL, retrieval date, and attribution.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import urllib.error
import urllib.request
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

USER_AGENT = "Agent-learning-medical-kb/1.0 (educational research project)"
SOURCE_NAME = "National Institute of Dental and Craniofacial Research (NIDCR)"
PAGES = {
    "gum-disease": "https://www.nidcr.nih.gov/health-info/gum-disease",
    "dry-mouth": "https://www.nidcr.nih.gov/health-info/dry-mouth",
    "tooth-decay": "https://www.nidcr.nih.gov/health-info/tooth-decay",
    "oral-cancer": "https://www.nidcr.nih.gov/health-info/oral-cancer",
    "tmd": "https://www.nidcr.nih.gov/health-info/tmd",
    "dental-fillings": "https://www.nidcr.nih.gov/health-info/dental-fillings",
}


class ArticleTextParser(HTMLParser):
    """Extract text inside main/article and ignore navigation and scripts."""

    BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "br", "div", "section"}
    SKIP_TAGS = {"script", "style", "nav", "footer", "header", "aside", "form", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.main_depth = 0
        self.found_main = False
        self.skip_depth = 0
        self.in_title = False
        self.title_parts: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "title":
            self.in_title = True
        if tag in {"main", "article"}:
            self.main_depth += 1
            self.found_main = True
        if tag in self.SKIP_TAGS and self.main_depth:
            self.skip_depth += 1
        if self.main_depth and not self.skip_depth and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        if tag in self.SKIP_TAGS and self.main_depth and self.skip_depth:
            self.skip_depth -= 1
        if self.main_depth and not self.skip_depth and tag in self.BLOCK_TAGS:
            self.parts.append("\n")
        if tag in {"main", "article"} and self.main_depth:
            self.main_depth -= 1

    def handle_data(self, data: str) -> None:
        value = data.strip()
        if not value:
            return
        if self.in_title:
            self.title_parts.append(value)
        if self.main_depth and not self.skip_depth:
            self.parts.append(value)


def download(url: str, destination: Path) -> bytes:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    destination.write_bytes(payload)
    return payload


def normalize_text(value: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in value.splitlines()]
    compact: list[str] = []
    for line in lines:
        if line and (not compact or compact[-1] != line):
            compact.append(line)
    return "\n\n".join(compact).strip()


def convert_page(slug: str, url: str, raw_html: bytes, output_dir: Path) -> Path:
    html_text = raw_html.decode("utf-8", errors="replace")
    parser = ArticleTextParser()
    parser.feed(html_text)
    body = normalize_text("\n".join(parser.parts))

    # Some site templates may not expose a <main>/<article> element. In that case
    # fail closed rather than indexing navigation, menus, and unrelated page text.
    if not parser.found_main or len(body) < 500:
        raise ValueError(f"Could not reliably extract main article body for {url}")

    title = normalize_text(" ".join(parser.title_parts)) or slug.replace("-", " ").title()
    reviewed = ""
    match = re.search(r"Last Reviewed\s*[:\n]?\s*([A-Za-z]+\s+\d{4})", body, re.I)
    if match:
        reviewed = match.group(1)

    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    lines = [
        f"# {title}", "",
        f"- Source: {SOURCE_NAME}",
        f"- Original URL: {url}",
        f"- Retrieved date: {date.today().isoformat()}",
        "- Content language: English",
        "- Copyright status: NIDCR states most website information is public domain unless otherwise noted; verify page-level third-party material before reuse.",
        "- Attribution: Credit NIDCR; include publication name, URL, and access date.",
    ]
    if reviewed:
        lines.append(f"- Last reviewed (as displayed on source page): {reviewed}")
    lines.extend(["", "## Source article text", "", body, ""])
    target = output_dir / f"nidcr_{slug}_{digest}.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NIDCR patient-facing oral-health education pages.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/knowledge/nidcr"))
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    raw_dir = output_dir.parent.parent / "medical_sources" / "nidcr"
    succeeded = 0
    failures: list[str] = []

    for slug, url in PAGES.items():
        try:
            raw_path = raw_dir / f"{slug}.html"
            payload = download(url, raw_path)
            converted = convert_page(slug, url, payload, output_dir)
            succeeded += 1
            print(f"[OK] {slug}: {converted}")
        except (OSError, urllib.error.URLError, ValueError) as exc:
            failures.append(f"{slug}: {exc}")
            print(f"[SKIP] {slug}: {exc}")

    print(f"NIDCR pages converted: {succeeded}/{len(PAGES)}")
    if failures:
        print("Failures:")
        for failure in failures:
            print(f"  - {failure}")
    if succeeded == 0:
        raise SystemExit("No NIDCR pages were converted; inspect network access or page structure.")


if __name__ == "__main__":
    main()
