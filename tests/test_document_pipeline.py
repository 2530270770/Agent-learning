"""Tests for document loading, chunking, and deterministic chunk identity."""

from app.knowledge.pipeline import load_and_split


def test_load_and_split_assigns_reproducible_document_and_chunk_ids(tmp_path):
    source = tmp_path / "guide.md"
    source.write_text("# Guide\n\nAlpha content for identity.\n", encoding="utf-8")

    first = load_and_split(tmp_path, chunk_size=100, chunk_overlap=10)
    second = load_and_split(tmp_path, chunk_size=100, chunk_overlap=10)

    assert len(first) == 1
    metadata = first[0].metadata
    assert metadata["document_id"].startswith("doc_")
    assert metadata["document_version_id"].startswith("ver_")
    assert metadata["chunk_id"].startswith("chunk_")
    assert metadata["content_hash"]
    assert metadata["section_path"] == "Guide"
    assert metadata["chunk_id"] == second[0].metadata["chunk_id"]

    source.write_text("# Guide\n\nUpdated content for identity.\n", encoding="utf-8")
    updated = load_and_split(tmp_path, chunk_size=100, chunk_overlap=10)
    assert updated[0].metadata["document_id"] == metadata["document_id"]
    assert updated[0].metadata["document_version_id"] != metadata["document_version_id"]
    assert updated[0].metadata["chunk_id"] != metadata["chunk_id"]
