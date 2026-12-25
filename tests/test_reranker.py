"""Tests for reranker contracts, ordering, trace preservation and failures."""

import pytest

from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTrace,
)
from app.rag.reranker import RerankingRetriever


def make_candidate(chunk_id: str, rank: int, *, dense_rank=None, sparse_rank=None):
    return RetrievalCandidate(
        chunk=ChunkRecord.from_document(
            f"document {chunk_id}",
            {"chunk_id": chunk_id, "source": "guide.md"},
        ),
        retriever="hybrid",
        rank=rank,
        dense_rank=dense_rank,
        sparse_rank=sparse_rank,
        rrf_score=1 / (60 + rank),
    )


def make_result():
    candidates = (
        make_candidate("first-by-rrf", 1, dense_rank=1, sparse_rank=3),
        make_candidate("second-by-rrf", 2, dense_rank=2, sparse_rank=2),
        make_candidate("third-by-rrf", 3, dense_rank=4, sparse_rank=1),
    )
    trace = RetrievalTrace(
        trace_id="rrf-trace",
        query="query",
        retrieval_mode="hybrid",
        candidate_count=3,
        returned_count=3,
        filtered_count=0,
        elapsed_ms=2.0,
        parameters={"fusion": "reciprocal_rank_fusion", "rrf_k": 60},
    )
    return RetrievalResult(candidates=candidates, trace=trace)


class StubRetriever:
    def __init__(self):
        self.result = make_result()
        self.calls = []
        self.closed = False

    def retrieve(self, query, *, top_k=5, filters=None, min_score=None):
        self.calls.append((query, top_k, filters, min_score))
        return self.result

    def close(self):
        self.closed = True


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, query, candidates):
        self.calls.append((query, [item.chunk.chunk_id for item in candidates]))
        return self.scores


def test_reranker_reorders_candidates_and_preserves_retrieval_signals():
    base = StubRetriever()
    reranker = FakeReranker([0.1, 0.9, 0.5])
    wrapped = RerankingRetriever(base, reranker, candidate_multiplier=3)

    result = wrapped.retrieve(
        "query", top_k=2, filters={"source": "guide.md"}, min_score=0.2
    )

    assert [item.chunk.chunk_id for item in result.candidates] == [
        "second-by-rrf", "third-by-rrf"
    ]
    first = result.candidates[0]
    assert first.rank == 1
    assert first.retrieval_rank == 2
    assert first.rerank_score == 0.9
    assert first.dense_rank == 2
    assert first.sparse_rank == 2
    assert first.rrf_score == pytest.approx(2 / 62)
    assert base.calls == [("query", 6, {"source": "guide.md"}, 0.2)]
    assert result.trace.retrieval_mode == "hybrid+rerank"
    assert result.trace.parameters["base_trace_id"] == "rrf-trace"
    assert result.stage_traces[-1].trace_id == "rrf-trace"
    assert result.stage_traces[-1].parameters["fusion"] == "reciprocal_rank_fusion"


def test_reranker_rejects_invalid_scores_and_bad_configuration():
    base = StubRetriever()
    with pytest.raises(ValueError, match="candidate_multiplier"):
        RerankingRetriever(base, FakeReranker([]), candidate_multiplier=0)
    with pytest.raises(RuntimeError, match="数量"):
        RerankingRetriever(base, FakeReranker([0.1])).retrieve("query")
    with pytest.raises(RuntimeError, match="非有限"):
        RerankingRetriever(base, FakeReranker([0.1, float("nan"), 0.3])).retrieve("query")


def test_reranker_empty_candidate_set_is_valid():
    base = StubRetriever()
    base.result = RetrievalResult(
        candidates=(),
        trace=RetrievalTrace(
            trace_id="empty",
            query="query",
            candidate_count=0,
            returned_count=0,
            filtered_count=0,
            elapsed_ms=1,
        ),
    )
    result = RerankingRetriever(base, FakeReranker([])).retrieve("query")
    assert result.candidates == ()
    assert result.trace.returned_count == 0
