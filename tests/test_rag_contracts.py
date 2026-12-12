"""Tests for stable chunk identity and content-free retrieval traces."""

from app.rag.contracts import ChunkRecord, RetrievalCandidate
from app.rag.tracing import build_retrieval_trace
from app.rag.contracts import RetrievalTraceCandidate


def test_legacy_chunk_identity_is_deterministic_and_content_sensitive():
    metadata = {"source": "docs/guide.md", "chunk_index": 2, "section": "Install"}
    first = ChunkRecord.from_document("same content", metadata)
    second = ChunkRecord.from_document("same content", metadata)
    changed = ChunkRecord.from_document("changed content", metadata)

    assert first.chunk_id == second.chunk_id
    assert first.document_id == second.document_id
    assert first.chunk_id != changed.chunk_id
    assert first.section_path == "Install"


def test_candidate_keeps_retrieval_and_rerank_scores_separate():
    chunk = ChunkRecord.from_document("content", {"source": "a.md"})
    candidate = RetrievalCandidate(
        chunk=chunk,
        retriever="dense",
        rank=2,
        raw_score=0.73,
        dense_rank=2,
        rerank_score=0.91,
    )
    assert candidate.raw_score == 0.73
    assert candidate.rerank_score == 0.91
    assert candidate.rank == 2


def test_trace_contains_candidate_identity_and_filter_reason_not_body():
    trace = build_retrieval_trace(
        query="query",
        candidate_count=1,
        returned_count=0,
        elapsed_ms=1.5,
        candidates=[
            RetrievalTraceCandidate(
                chunk_id="chunk_1",
                rank=1,
                raw_score=0.2,
                accepted=False,
                filter_reason="below_min_score",
            )
        ],
        filter_reasons={"below_min_score": 1},
    )
    serialized = trace.model_dump()
    assert serialized["candidates"][0]["chunk_id"] == "chunk_1"
    assert "content" not in str(serialized)
    assert trace.filtered_count == 1
