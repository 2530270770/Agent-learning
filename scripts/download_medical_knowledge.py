"""Download public medical knowledge sources into the project's raw knowledge directory.

Sources:
- OpenCMKG: Chinese medical knowledge graph; academic research only, non-commercial.
- MedlinePlus: official NLM health-topic XML; attribution required.

Raw source files are preserved separately. This script does not generate medical facts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import html
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

OPENCMKG_BASE = "https://raw.githubusercontent.com/RuiqingDing/OpenCMKG/main"
MEDLINEPLUS_INDEX = "https://medlineplus.gov/xml.html"
USER_AGENT = "Agent-learning-medical-kb/1.0 (educational research project)"


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        value = data.strip()
        if value:
            self.parts.append(value)


def fetch(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=90) as response, destination.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
    print(f"Downloaded {url} -> {destination}")


def download_opencmkg(output_dir: Path) -> int:
    raw_dir = output_dir.parent / "medical_sources" / "opencmkg"
    raw_triples = raw_dir / "triples.txt"
    fetch(f"{OPENCMKG_BASE}/triples.txt", raw_triples)
    fetch(f"{OPENCMKG_BASE}/entities_dict.txt", raw_dir / "entities_dict.txt")

    target = output_dir / "opencmkg"
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("opencmkg_*.md"):
        old.unlink()

    rows = []
    with raw_triples.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) >= 3 and any(cell.strip() for cell in row[:3]):
                rows.append([cell.strip() for cell in row[:3]])

    batch_size = 250
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        lines = [
            "# OpenCMKG 中文医疗知识图谱三元组", "",
            "- Dataset: OpenCMKG",
            "- Original repository: https://github.com/RuiqingDing/OpenCMKG",
            "- Source file: triples.txt",
            f"- Retrieved date: {date.today().isoformat()}",
            "- Usage: 仅限学术研究，不得用于商业用途（遵循原项目声明）",
            f"- Records: {len(batch)}", "",
            "以下内容为原始三元组的逐条序列化，未生成或补写医学事实。", "",
        ]
        lines.extend(
            f"- 主体：{s}；关系：{r}；客体：{o}" for s, r, o in batch
        )
        index = offset // batch_size + 1
        (target / f"opencmkg_{index:05d}.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    print(f"OpenCMKG triples: {len(rows)}")
    return len(rows)


def clean_html_fragment(value: str) -> str:
    parser = TextExtractor()
    parser.feed(value or "")
    return re.sub(r"\s+", " ", html.unescape(" ".join(parser.parts))).strip()


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child_text(element: ET.Element, names: set[str]) -> str:
    for child in list(element):
        if local_name(child.tag) in names:
            value = " ".join(part.strip() for part in child.itertext() if part.strip())
            return clean_html_fragment(value)
    return ""


def download_medlineplus(output_dir: Path) -> int:
    raw_dir = output_dir.parent / "medical_sources" / "medlineplus"
    index_path = raw_dir / "xml_index.html"
    fetch(MEDLINEPLUS_INDEX, index_path)
    page = index_path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(
        r'href=["\']([^"\']*mplus_topics_compressed_\d{4}-\d{2}-\d{2}\.zip)["\']',
        page, flags=re.IGNORECASE,
    )
    if not matches:
        raise RuntimeError("No MedlinePlus compressed health-topic XML link found.")

    zip_url = urljoin(MEDLINEPLUS_INDEX, matches[0])
    raw_zip = raw_dir / Path(matches[0]).name
    fetch(zip_url, raw_zip)

    extracted = raw_dir / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw_zip) as archive:
        xml_names = [name for name in archive.namelist() if name.lower().endswith(".xml")]
        if not xml_names:
            raise RuntimeError("MedlinePlus ZIP contains no XML file.")
        xml_path = extracted / Path(xml_names[0]).name
        with archive.open(xml_names[0]) as source, xml_path.open("wb") as target_file:
            target_file.write(source.read())

    target = output_dir / "medlineplus"
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("medlineplus_*.md"):
        old.unlink()

    count = 0
    for _, element in ET.iterparse(xml_path, events=("end",)):
        if local_name(element.tag) != "health-topic":
            continue
        attrs = element.attrib
        language = attrs.get("language", "").lower()
        if language and language not in {"english", "en"}:
            element.clear()
            continue
        title = attrs.get("title", "").strip()
        summary = child_text(element, {"full-summary", "summary"})
        if not title or not summary:
            element.clear()
            continue

        url = attrs.get("url", "")
        topic_id = attrs.get("id", "")
        aliases = child_text(element, {"also-called"})
        digest = hashlib.sha1((topic_id or url or title).encode("utf-8")).hexdigest()[:12]
        lines = [
            f"# {title}", "",
            "- Source: MedlinePlus, U.S. National Library of Medicine (NLM)",
            f"- Original URL: {url}",
            f"- Topic ID: {topic_id}",
            f"- Date created: {attrs.get('date-created', '')}",
            f"- Retrieved date: {date.today().isoformat()}",
            "- Language: English",
            "- Attribution: Source: MedlinePlus, National Library of Medicine.", "",
            "## Health information summary", "", summary,
        ]
        if aliases:
            lines.extend(["", "## Also called", "", aliases])
        (target / f"medlineplus_{digest}.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        count += 1
        element.clear()

    print(f"MedlinePlus topics converted: {count}")
    return count


def download_epfl_guidelines(output_dir: Path) -> int:
    """Download the EPFL public guideline JSONL subset and preserve source metadata."""
    raw_dir = output_dir.parent / "medical_sources" / "epfl_guidelines"
    raw_jsonl = raw_dir / "open_guidelines.jsonl"
    url = "https://huggingface.co/datasets/epfl-llm/guidelines/resolve/main/open_guidelines.jsonl"
    fetch(url, raw_jsonl)

    target = output_dir / "epfl_guidelines"
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("epfl_guideline_*.md"):
        old.unlink()

    count = 0
    with raw_jsonl.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            text = (record.get("clean_text") or record.get("raw_text") or "").strip()
            if not text:
                continue
            title = (record.get("title") or f"Guideline record {line_number}").strip()
            source = record.get("source") or "EPFL Clinical Guidelines dataset"
            source_url = record.get("url") or ""
            record_id = record.get("id") or str(line_number)
            digest = hashlib.sha1(str(record_id).encode("utf-8")).hexdigest()[:12]
            lines = [
                f"# {title}", "",
                "- Dataset: EPFL Clinical Guidelines (MediTron corpus subset)",
                f"- Dataset record ID: {record_id}",
                f"- Original source: {source}",
                f"- Original URL: {source_url}",
                "- Language: English",
                "- Dataset license label: Common Crawl Foundation Terms of Use",
                "- Knowledge cutoff stated by dataset card: 2023-08",
                "- Retrieved date: " + date.today().isoformat(), "",
                text,
            ]
            (target / f"epfl_guideline_{digest}.md").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            count += 1

    print(f"EPFL guideline records converted: {count}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public medical knowledge sources.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/knowledge"))
    parser.add_argument("--source", choices=("all", "opencmkg", "medlineplus", "epfl_guidelines"), default="all")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    if args.source in {"all", "opencmkg"}:
        download_opencmkg(output)
    if args.source in {"all", "medlineplus"}:
        download_medlineplus(output)
    if args.source == "epfl_guidelines":
        download_epfl_guidelines(output)
    print(f"Medical knowledge documents are under: {output}")
    print("Review source/license notices before indexing. Then rebuild the RAG indexes.")


if __name__ == "__main__":
    main()
