"""Document loading, chunking, and stable chunk identity assignment."""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.documents import Document

from app.knowledge.loader import load_documents
from app.knowledge.splitter import split_documents


def load_and_split(
    source_dir: str | Path,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Load and split files, attaching deterministic source/version/chunk IDs."""
    source_root = Path(source_dir).resolve()
    if source_root.is_file():
        source_root = source_root.parent

    loaded = load_documents(Path(source_dir))
    chunks = split_documents(
        loaded, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    counters: dict[tuple[str, str, str], int] = {}
    documents: list[Document] = []

    for chunk in chunks:
        metadata = dict(chunk.metadata)
        source = str(metadata.get("source") or "unknown")
        source_path = Path(source).resolve()
        try:
            relative_source = source_path.relative_to(source_root).as_posix()
        except ValueError:
            relative_source = source_path.name

        if source_path.is_file():
            file_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        else:
            file_digest = hashlib.sha256(source.encode("utf-8")).hexdigest()

        page = str(metadata.get("page") or "")
        section = str(metadata.get("section") or "")
        counter_key = (relative_source, page, section)
        chunk_index = counters.get(counter_key, 0)
        counters[counter_key] = chunk_index + 1

        content_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
        document_id = "doc_" + hashlib.sha256(
            relative_source.encode("utf-8")
        ).hexdigest()
        document_version_id = "ver_" + file_digest
        chunker_version = f"recursive-token-v2:bge-small-zh-v1.5:{chunk_size}:{chunk_overlap}"
        identity_payload = (
            f"{document_version_id}:{chunker_version}:{chunk_index}:"
            f"{page}:{section}:{content_hash}"
        )
        chunk_id = "chunk_" + hashlib.sha256(
            identity_payload.encode("utf-8")
        ).hexdigest()

        metadata.update(
            {
                "document_id": document_id,
                "document_version_id": document_version_id,
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "chunker_version": chunker_version,
                "content_hash": content_hash,
                "chunk_level": 1,
                "section_path": section or None,
            }
        )
        documents.append(Document(page_content=chunk.content, metadata=metadata))

    return documents
