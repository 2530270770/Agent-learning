"""Unit tests for the single LangChain FAISS retrieval adapter."""
from types import SimpleNamespace

import pytest

from app.rag.retriever import KnowledgeRetriever


class FakeStore:
    def similarity_search_with_score(self, query, k):
        assert query == "test query"
        assert k == 3
        return [
            (SimpleNamespace(page_content="relevant", metadata={"source": "a.txt"}), 0.91),
            (SimpleNamespace(page_content="weak", metadata={"source": "b.txt"}), 0.21),
        ]


def test_retriever_returns_metadata_content_and_score():
    retriever = KnowledgeRetriever(store=FakeStore())
    results = retriever.retrieve("test query", top_k=3, min_score=0.4)
    assert results == [{"source": "a.txt", "content": "relevant", "score": 0.91}]


@pytest.mark.parametrize("query", ["", "   "])
def test_retriever_rejects_empty_query(query):
    retriever = KnowledgeRetriever(store=FakeStore())
    with pytest.raises(ValueError, match="query"):
        retriever.retrieve(query)


def test_retriever_rejects_non_positive_top_k():
    retriever = KnowledgeRetriever(store=FakeStore())
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("test query", top_k=0)
