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


def test_close_hybrid_retriever_closes_cached_branches_once(monkeypatch):
    from functools import lru_cache

    class FakeRetriever:
        def __init__(self):
            self.close_count = 0

        def retrieve(self, *args, **kwargs):
            raise NotImplementedError

        def close(self):
            self.close_count += 1

    dense = FakeRetriever()
    sparse = FakeRetriever()

    @lru_cache(maxsize=1)
    def cached_dense():
        return dense

    @lru_cache(maxsize=1)
    def cached_sparse():
        return sparse

    @lru_cache(maxsize=1)
    def cached_hybrid():
        from app.rag.hybrid_retriever import HybridRetriever

        return HybridRetriever(cached_dense(), cached_sparse())

    monkeypatch.setattr(rag_factory, "get_dense_retriever", cached_dense)
    monkeypatch.setattr(rag_factory, "get_sparse_retriever", cached_sparse)
    monkeypatch.setattr(rag_factory, "get_hybrid_retriever", cached_hybrid)

    cached_hybrid()
    rag_factory.close_hybrid_retriever()

    assert dense.close_count == 1
    assert sparse.close_count == 1
    assert cached_dense.cache_info().currsize == 0
    assert cached_sparse.cache_info().currsize == 0
    assert cached_hybrid.cache_info().currsize == 0


def test_close_hybrid_retriever_cleans_up_partially_initialized_branches(monkeypatch):
    from functools import lru_cache

    class FakeRetriever:
        def __init__(self):
            self.close_count = 0

        def close(self):
            self.close_count += 1

    dense = FakeRetriever()
    sparse = FakeRetriever()

    @lru_cache(maxsize=1)
    def cached_dense():
        return dense

    @lru_cache(maxsize=1)
    def cached_sparse():
        return sparse

    @lru_cache(maxsize=1)
    def empty_hybrid():
        raise RuntimeError("Milvus unavailable")

    monkeypatch.setattr(rag_factory, "get_dense_retriever", cached_dense)
    monkeypatch.setattr(rag_factory, "get_sparse_retriever", cached_sparse)
    monkeypatch.setattr(rag_factory, "get_hybrid_retriever", empty_hybrid)
    cached_dense()
    cached_sparse()

    rag_factory.close_hybrid_retriever()

    assert dense.close_count == 1
    assert sparse.close_count == 1
    assert cached_dense.cache_info().currsize == 0
    assert cached_sparse.cache_info().currsize == 0
