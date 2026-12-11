"""Boundary tests for the LangChain FAISS retrieval adapter."""
from types import SimpleNamespace

import pytest

from app.rag.retriever import KnowledgeRetriever


class FakeStore:
    def __init__(self, pairs=None, error=None):
        self.pairs = pairs if pairs is not None else [
            (SimpleNamespace(page_content="relevant", metadata={"source": "a.txt"}), 0.91),
            (SimpleNamespace(page_content="boundary", metadata={"source": "b.txt"}), 0.40),
            (SimpleNamespace(page_content="weak", metadata={"source": "c.txt"}), 0.21),
        ]
        self.error = error
        self.calls = []

    def similarity_search_with_score(self, query, k):
        self.calls.append((query, k))
        if self.error:
            raise self.error
        return self.pairs


def test_retriever_returns_metadata_content_and_score():
    retriever = KnowledgeRetriever(store=FakeStore())
    results = retriever.retrieve("test query", top_k=3, min_score=0.4)
    assert results == [
        {"source": "a.txt", "content": "relevant", "score": 0.91},
        {"source": "b.txt", "content": "boundary", "score": 0.40},
    ]


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_retriever_rejects_invalid_query(query):
    retriever = KnowledgeRetriever(store=FakeStore())
    with pytest.raises(ValueError, match="query"):
        retriever.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, None])
def test_retriever_rejects_invalid_top_k(top_k):
    retriever = KnowledgeRetriever(store=FakeStore())
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("test query", top_k=top_k)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -float("inf"), "bad"])
def test_retriever_rejects_non_finite_or_invalid_threshold(threshold):
    retriever = KnowledgeRetriever(store=FakeStore())
    with pytest.raises(ValueError, match="min_score"):
        retriever.retrieve("test query", min_score=threshold)


def test_retriever_preserves_store_ranking_and_accepts_negative_threshold():
    store = FakeStore()
    results = KnowledgeRetriever(store=store).retrieve(
        "test query", top_k=3, min_score=-0.5
    )
    assert [item["score"] for item in results] == [0.91, 0.40, 0.21]
    assert store.calls == [("test query", 3)]


def test_retriever_skips_nan_and_infinite_scores():
    pairs = [
        (SimpleNamespace(page_content="nan", metadata={}), float("nan")),
        (SimpleNamespace(page_content="inf", metadata={}), float("inf")),
        (SimpleNamespace(page_content="valid", metadata={"source": "ok"}), 0.7),
    ]
    results = KnowledgeRetriever(store=FakeStore(pairs)).retrieve(
        "test query", top_k=3, min_score=0.0
    )
    assert results == [{"source": "ok", "content": "valid", "score": 0.7}]


def test_retriever_returns_empty_when_nothing_meets_threshold():
    results = KnowledgeRetriever(store=FakeStore()).retrieve(
        "test query", top_k=3, min_score=0.99
    )
    assert results == []


def test_retriever_handles_fewer_results_than_top_k():
    store = FakeStore(pairs=[
        (SimpleNamespace(page_content="only one", metadata={}), 0.8)
    ])
    results = KnowledgeRetriever(store=store).retrieve("test query", top_k=5)
    assert len(results) == 1


def test_retriever_propagates_store_errors():
    store = FakeStore(error=RuntimeError("FAISS unavailable"))
    with pytest.raises(RuntimeError, match="FAISS unavailable"):
        KnowledgeRetriever(store=store).retrieve("test query")


def test_retriever_does_not_mutate_document_metadata():
    document = SimpleNamespace(page_content="body", metadata={"source": "a.txt"})
    KnowledgeRetriever(store=FakeStore(pairs=[(document, 0.8)])).retrieve("test query")
    assert document.metadata == {"source": "a.txt"}
