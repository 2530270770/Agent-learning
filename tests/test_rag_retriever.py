"""Boundary tests for the structured FAISS dense retrieval adapter."""

from types import SimpleNamespace

import pytest

from app.rag.retriever import FaissDenseRetriever, KnowledgeRetriever, load_and_split


class FakeStore:
    def __init__(self, pairs=None, error=None):
        self.pairs = pairs if pairs is not None else [
            (SimpleNamespace(page_content="relevant", metadata={"source": "a.txt"}), 0.91),
            (SimpleNamespace(page_content="boundary", metadata={"source": "b.txt"}), 0.40),
            (SimpleNamespace(page_content="weak", metadata={"source": "c.txt"}), 0.21),
        ]
        self.error = error
        self.calls = []

    def similarity_search_with_score(self, query, k, **kwargs):
        self.calls.append((query, k, kwargs))
        if self.error:
            raise self.error
        return self.pairs


def test_retriever_returns_structured_candidates_and_trace():
    store = FakeStore()
    result = FaissDenseRetriever(store=store).retrieve(
        "test query", top_k=3, min_score=0.4
    )
    assert [item.chunk.content for item in result.candidates] == ["relevant", "boundary"]
    assert [item.rank for item in result.candidates] == [1, 2]
    assert [item.raw_score for item in result.candidates] == [0.91, 0.40]
    assert result.candidates[0].score_metric == "IP"
    assert result.candidates[0].score_direction == "higher_is_better"
    assert result.trace.candidate_count == 3
    assert result.trace.returned_count == 2
    assert result.trace.filtered_count == 1
    assert result.trace.filter_reasons == {"below_min_score": 1}
    assert result.trace.parameters == {
        "top_k": 3,
        "min_score": 0.4,
        "score_metric": "IP",
        "score_direction": "higher_is_better",
        "filters": {},
    }
    assert result.trace.candidates[2].accepted is False
    assert result.trace.candidates[2].filter_reason == "below_min_score"
    assert "content" not in result.trace.candidates[0].model_dump()
    assert store.calls == [("test query", 3, {})]


def test_knowledge_retriever_remains_backward_compatible():
    assert KnowledgeRetriever is FaissDenseRetriever


def test_structured_result_has_legacy_projection():
    result = FaissDenseRetriever(store=FakeStore()).retrieve(
        "test query", top_k=3, min_score=0.4
    )
    rows = result.to_legacy_dicts()
    assert [row["content"] for row in rows] == ["relevant", "boundary"]
    assert [row["score"] for row in rows] == [0.91, 0.40]
    assert rows[0]["score_metric"] == "IP"
    assert rows[0]["score_direction"] == "higher_is_better"
    assert [row["rank"] for row in rows] == [1, 2]
    assert all(row["chunk_id"].startswith("chunk_") for row in rows)


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_retriever_rejects_invalid_query(query):
    with pytest.raises(ValueError, match="query"):
        FaissDenseRetriever(store=FakeStore()).retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, None])
def test_retriever_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        FaissDenseRetriever(store=FakeStore()).retrieve("test query", top_k=top_k)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -float("inf"), "bad"])
def test_retriever_rejects_non_finite_or_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="min_score"):
        FaissDenseRetriever(store=FakeStore()).retrieve(
            "test query", min_score=threshold
        )


def test_retriever_preserves_store_ranking_and_accepts_negative_threshold():
    store = FakeStore()
    result = FaissDenseRetriever(store=store).retrieve(
        "test query", top_k=3, min_score=-0.5
    )
    assert [item.raw_score for item in result.candidates] == [0.91, 0.40, 0.21]
    assert [item.rank for item in result.candidates] == [1, 2, 3]
    assert store.calls == [("test query", 3, {})]


def test_retriever_skips_nan_and_infinite_scores_but_traces_them():
    pairs = [
        (SimpleNamespace(page_content="nan", metadata={}), float("nan")),
        (SimpleNamespace(page_content="inf", metadata={}), float("inf")),
        (SimpleNamespace(page_content="valid", metadata={"source": "ok"}), 0.7),
    ]
    result = FaissDenseRetriever(store=FakeStore(pairs)).retrieve(
        "test query", top_k=3, min_score=0.0
    )
    assert [item.chunk.content for item in result.candidates] == ["valid"]
    assert result.candidates[0].rank == 3
    assert result.trace.filter_reasons == {"invalid_score": 2}


def test_retriever_returns_empty_when_nothing_meets_threshold():
    result = FaissDenseRetriever(store=FakeStore()).retrieve(
        "test query", top_k=3, min_score=0.99
    )
    assert result.candidates == ()
    assert result.trace.returned_count == 0


def test_retriever_handles_fewer_results_than_top_k():
    store = FakeStore(pairs=[
        (SimpleNamespace(page_content="only one", metadata={}), 0.8)
    ])
    result = FaissDenseRetriever(store=store).retrieve("test query", top_k=5)
    assert len(result.candidates) == 1


def test_retriever_propagates_store_errors():
    store = FakeStore(error=RuntimeError("FAISS unavailable"))
    with pytest.raises(RuntimeError, match="FAISS unavailable"):
        FaissDenseRetriever(store=store).retrieve("test query")


def test_retriever_passes_metadata_filters_to_faiss():
    store = FakeStore()
    FaissDenseRetriever(store=store).retrieve(
        "test query", top_k=3, min_score=None, filters={"source": "a.txt"}
    )
    assert store.calls == [("test query", 3, {"filter": {"source": "a.txt"}})]


def test_retriever_does_not_mutate_document_metadata():
    document = SimpleNamespace(page_content="body", metadata={"source": "a.txt"})
    FaissDenseRetriever(store=FakeStore(pairs=[(document, 0.8)])).retrieve("test query")
    assert document.metadata == {"source": "a.txt"}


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
