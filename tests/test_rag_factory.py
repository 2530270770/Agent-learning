"""Tests for RAG retriever construction and dependency boundaries."""

import app.rag.factory as rag_factory
from app.rag.sparse_retriever import MilvusSparseRetriever


class FakeSparseStore:
    def search_sparse(self, query_text, *, top_k=5, filters=None):
        return []

    def close(self):
        pass


def test_sparse_retriever_factory_does_not_load_embedding_model(monkeypatch):
    expected_dimension = 768
    captured = {}

    def unexpected_embedding_model(*args, **kwargs):
        raise AssertionError("SparseRetriever factory must not load EmbeddingModel")

    def fake_create_vector_store(**kwargs):
        captured.update(kwargs)
        return FakeSparseStore()

    monkeypatch.setattr(rag_factory, "EmbeddingModel", unexpected_embedding_model)
    monkeypatch.setattr(rag_factory, "create_vector_store", fake_create_vector_store)
    monkeypatch.setattr(rag_factory.settings, "embedding_dimension", expected_dimension)

    # Avoid a previously cached retriever hiding the factory behavior.
    rag_factory.get_sparse_retriever.cache_clear()
    try:
        retriever = rag_factory.get_sparse_retriever()
    finally:
        rag_factory.get_sparse_retriever.cache_clear()

    assert isinstance(retriever, MilvusSparseRetriever)
    assert captured == {
        "dimension": expected_dimension,
        "backend": "milvus",
        "collection_name": rag_factory.settings.milvus_sparse_collection_name,
        "enable_bm25": True,
    }
