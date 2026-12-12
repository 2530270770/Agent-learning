"""Composition root for selecting a configured dense retrieval backend."""

from functools import lru_cache

from app.config import settings
from app.rag.dense_retriever import DenseRetriever


@lru_cache(maxsize=1)
def get_dense_retriever() -> DenseRetriever:
    backend = settings.vector_store_backend.lower()
    if backend == "faiss":
        from app.rag.retriever import FaissDenseRetriever

        return FaissDenseRetriever(index_dir=settings.faiss_index_dir)
    if backend == "milvus":
        from app.rag.milvus_retriever import MilvusDenseRetriever

        return MilvusDenseRetriever(
            uri=settings.milvus_uri,
            collection_name=settings.milvus_collection_name,
            metric_type=settings.milvus_metric_type,
        )
    raise ValueError(f"不支持的向量检索后端：{backend}")


def get_retriever() -> DenseRetriever:
    """Backward-compatible factory name for older application imports."""
    return get_dense_retriever()


def close_dense_retriever() -> None:
    """Close the cached backend during application shutdown, if it was created."""
    if get_dense_retriever.cache_info().currsize == 0:
        return
    retriever = get_dense_retriever()
    close = getattr(retriever, "close", None)
    if callable(close):
        close()
    get_dense_retriever.cache_clear()
