"""Factory for selecting the configured vector data-management backend."""

from app.config import settings
from app.rag.vector_store import FaissVectorStore, MilvusVectorStore, VectorStore


def create_vector_store(
    *,
    dimension: int,
    backend: str | None = None,
) -> VectorStore:
    """Create a VectorStore for the configured FAISS or Milvus backend.

    The caller owns the returned instance and must call close() at shutdown.
    """
    selected = (backend or settings.vector_store_backend).lower()
    print(f"[RAG] 当前使用的向量数据库: {settings.vector_store_backend}")
    if selected == "faiss":
        return FaissVectorStore(
            dimension=dimension,
            index_dir=settings.faiss_index_dir,
        )
    if selected == "milvus":
        return MilvusVectorStore(
            uri=settings.milvus_uri,
            collection_name=settings.milvus_collection_name,
            dimension=dimension,
            metric_type=settings.milvus_metric_type,
        )
    raise ValueError(f"不支持的向量存储后端：{selected}")
