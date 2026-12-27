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
            {"chunk_id": chunk_id, "source": "guide.md", "chunk_level": 3},
        ),
        retriever="hybrid",
        rank=rank,
        dense_rank=dense_rank,
        sparse_rank=sparse_rank,
        rrf_score=(
            sum(
                1 / (60 + value)
                for value in (dense_rank, sparse_rank)
                if value is not None
            )
            if dense_rank is not None or sparse_rank is not None
            else 1 / (60 + rank)
        ),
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


def test_reranker_deduplicates_same_chunk_context_before_scoring():
    base = StubRetriever()
    original = make_candidate("duplicate-a", 1)
    duplicate = original.model_copy(update={
        "chunk": original.chunk.model_copy(update={"chunk_id": "duplicate-b"}),
        "rank": 2,
        "rrf_score": (original.rrf_score or 0.0) - 0.0001,
    })
    base.result = RetrievalResult(
        candidates=(original, duplicate, make_candidate("different", 3)),
        trace=base.result.trace,
    )
    reranker = FakeReranker([0.8, 0.7])

    result = RerankingRetriever(base, reranker).retrieve("query", top_k=3)

    assert reranker.calls == [("query", ["duplicate-a", "different"])]
    assert [item.chunk.chunk_id for item in result.candidates] == [
        "duplicate-a", "different"
    ]
    assert result.trace.filter_reasons["duplicate_content_candidates"] == 1
    assert result.trace.parameters["duplicate_content_count"] == 1


def test_reranker_keeps_same_text_in_different_sections():
    base = StubRetriever()
    original = make_candidate("same-a", 1)
    other_context = original.model_copy(update={
        "chunk": original.chunk.model_copy(update={
            "chunk_id": "same-b",
            "section_path": "another section",
        }),
        "rank": 2,
    })
    base.result = RetrievalResult(
        candidates=(original, other_context),
        trace=base.result.trace,
    )
    reranker = FakeReranker([0.8, 0.7])

    result = RerankingRetriever(base, reranker).retrieve("query", top_k=2)

    assert reranker.calls == [("query", ["same-a", "same-b"])]
    assert len(result.candidates) == 2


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


def test_cross_encoder_adapter_loads_lazily_and_scores_query_chunk_pairs(monkeypatch):
    import app.rag.reranker as reranker_module

    created = []

    class FakeCrossEncoder:
        def __init__(self, model_name, **kwargs):
            created.append((model_name, kwargs))

        def predict(self, pairs, **kwargs):
            assert pairs == [
                ("what is RRF?", "document first-by-rrf"),
                ("what is RRF?", "document second-by-rrf"),
                ("what is RRF?", "document third-by-rrf"),
            ]
            assert kwargs["show_progress_bar"] is False
            return [0.2, 0.8, 0.4]

    monkeypatch.setattr(reranker_module, "CrossEncoder", FakeCrossEncoder)
    adapter = reranker_module.CrossEncoderReranker(
        "fake-cross-encoder", batch_size=4, max_length=256, device="cpu"
    )

    assert created == []
    scores = adapter.score("what is RRF?", make_result().candidates)

    assert scores == [0.2, 0.8, 0.4]
    assert created == [
        ("fake-cross-encoder", {"max_length": 256, "device": "cpu"})
    ]
