"""Composition root for dense, sparse, and hybrid retrievers."""
from functools import lru_cache
from typing import cast
from app.config import settings
from app.knowledge.embeddings import EmbeddingModel
from app.rag.dense_retriever import DenseRetriever
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.sparse_retriever import MilvusSparseRetriever, SparseVectorStore
from app.rag.vector_store_factory import create_vector_store
from app.rag.vector_store_retriever import VectorStoreDenseRetriever


@lru_cache(maxsize=1)
def get_dense_retriever() -> DenseRetriever:
    embedding_model = EmbeddingModel(
        query_cache_size=settings.query_embedding_cache_size,
        query_cache_enabled=settings.query_embedding_cache_enabled,
    )
    dimension = embedding_model.model.get_sentence_embedding_dimension()
    return VectorStoreDenseRetriever(
        create_vector_store(dimension=int(dimension)),
        embedding_model=embedding_model,
    )


@lru_cache(maxsize=1)
def get_sparse_retriever() -> MilvusSparseRetriever:
    """Create a dedicated BM25 Collection without loading the embedding model."""
    store = create_vector_store(
        dimension=settings.embedding_dimension, backend="milvus",
        collection_name=settings.milvus_sparse_collection_name, enable_bm25=True,
    )
    return MilvusSparseRetriever(cast(SparseVectorStore, store))


@lru_cache(maxsize=1)
def get_hybrid_retriever() -> HybridRetriever:
    return HybridRetriever(
        dense_retriever=get_dense_retriever(),
        sparse_retriever=get_sparse_retriever(),
        rrf_k=settings.hybrid_rrf_k,
        candidate_multiplier=settings.hybrid_candidate_multiplier,
    )


def get_retriever() -> DenseRetriever:
    return get_dense_retriever()


def close_dense_retriever() -> None:
    if get_dense_retriever.cache_info().currsize == 0:
        return
    get_dense_retriever().close()
    get_dense_retriever.cache_clear()


def close_sparse_retriever() -> None:
    if get_sparse_retriever.cache_info().currsize == 0:
        return
    get_sparse_retriever().close()
    get_sparse_retriever.cache_clear()


def close_hybrid_retriever() -> None:
    """Close cached hybrid resources, including partially initialized branches."""
    if get_hybrid_retriever.cache_info().currsize:
        hybrid = get_hybrid_retriever()
        get_hybrid_retriever.cache_clear()
        hybrid.close()
        get_dense_retriever.cache_clear()
        get_sparse_retriever.cache_clear()
        return
    close_dense_retriever()
    close_sparse_retriever()
