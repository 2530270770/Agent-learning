"""Composition root for flat and hierarchical retrieval pipelines."""

from functools import lru_cache
from typing import cast

from app.config import settings
from app.knowledge.embeddings import EmbeddingModel
from app.rag.dense_retriever import DenseRetriever
from app.rag.hierarchical_retriever import HierarchicalHybridRetriever
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.parent_store_factory import create_parent_store
from app.rag.reranker import CrossEncoderReranker, RerankingRetriever
from app.rag.retriever import Retriever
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
    store = create_vector_store(
        dimension=settings.embedding_dimension,
        backend="milvus",
        collection_name=settings.milvus_sparse_collection_name,
        enable_bm25=True,
    )
    return MilvusSparseRetriever(cast(SparseVectorStore, store))


@lru_cache(maxsize=1)
def get_hybrid_retriever() -> HybridRetriever:
    """Return the un-reranked RRF retriever for baselines and comparisons."""
    return HybridRetriever(
        dense_retriever=get_dense_retriever(),
        sparse_retriever=get_sparse_retriever(),
        rrf_k=settings.hybrid_rrf_k,
        candidate_multiplier=settings.hybrid_candidate_multiplier,
    )


@lru_cache(maxsize=1)
def get_hierarchical_hybrid_retriever() -> HierarchicalHybridRetriever:
    """Return the un-reranked hierarchical retriever."""
    embedding_model = EmbeddingModel(
        query_cache_size=settings.query_embedding_cache_size,
        query_cache_enabled=settings.query_embedding_cache_enabled,
    )
    dimension = int(embedding_model.model.get_sentence_embedding_dimension())
    dense_store = create_vector_store(
        dimension=dimension,
        backend="milvus",
        collection_name=settings.milvus_hierarchical_collection_name,
    )
    sparse_store = None
    parent_store = None
    try:
        sparse_store = create_vector_store(
            dimension=settings.embedding_dimension,
            backend="milvus",
            collection_name=settings.milvus_hierarchical_sparse_collection_name,
            enable_bm25=True,
        )
        parent_store = create_parent_store()
        dense = VectorStoreDenseRetriever(
            dense_store, embedding_model=embedding_model
        )
        sparse = MilvusSparseRetriever(cast(SparseVectorStore, sparse_store))
        return HierarchicalHybridRetriever(
            dense,
            sparse,
            parent_store,
            rrf_k=settings.hybrid_rrf_k,
            candidate_multiplier=settings.hybrid_candidate_multiplier,
        )
    except Exception:
        dense_store.close()
        if sparse_store is not None:
            sparse_store.close()
        if parent_store is not None:
            parent_store.close()
        raise


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker(
        settings.reranker_model,
        batch_size=settings.reranker_batch_size,
        max_length=settings.reranker_max_length,
        device=settings.reranker_device,
    )


@lru_cache(maxsize=1)
def get_reranked_hybrid_retriever() -> Retriever:
    base = get_hybrid_retriever()
    if not settings.reranker_enabled:
        return base
    return RerankingRetriever(
        base, get_reranker(),
        candidate_multiplier=settings.reranker_candidate_multiplier,
    )


@lru_cache(maxsize=1)
def get_reranked_hierarchical_retriever() -> Retriever:
    base = get_hierarchical_hybrid_retriever()
    if not settings.reranker_enabled:
        return base
    return RerankingRetriever(
        base, get_reranker(),
        candidate_multiplier=settings.reranker_candidate_multiplier,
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
    if get_reranked_hybrid_retriever.cache_info().currsize:
        wrapped = get_reranked_hybrid_retriever()
        get_reranked_hybrid_retriever.cache_clear()
        wrapped.close()
        get_reranker.cache_clear()
        get_hybrid_retriever.cache_clear()
        get_dense_retriever.cache_clear()
        get_sparse_retriever.cache_clear()
        return
    if get_hybrid_retriever.cache_info().currsize:
        hybrid = get_hybrid_retriever()
        get_hybrid_retriever.cache_clear()
        hybrid.close()
        get_dense_retriever.cache_clear()
        get_sparse_retriever.cache_clear()
        return
    close_dense_retriever()
    close_sparse_retriever()


def close_hierarchical_hybrid_retriever() -> None:
    if get_reranked_hierarchical_retriever.cache_info().currsize:
        wrapped = get_reranked_hierarchical_retriever()
        get_reranked_hierarchical_retriever.cache_clear()
        wrapped.close()
        get_reranker.cache_clear()
        get_hierarchical_hybrid_retriever.cache_clear()
        return
    if get_hierarchical_hybrid_retriever.cache_info().currsize == 0:
        return
    retriever = get_hierarchical_hybrid_retriever()
    get_hierarchical_hybrid_retriever.cache_clear()
    retriever.close()
