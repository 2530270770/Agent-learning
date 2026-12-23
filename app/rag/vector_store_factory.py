"""Factory for selecting the configured vector data-management backend."""

from app.config import settings
from app.rag.vector_store import FaissVectorStore, MilvusVectorStore, VectorStore


def create_vector_store(
    *,
    dimension: int,
    backend: str | None = None,
    collection_name: str | None = None,
    enable_bm25: bool = False,
) -> VectorStore:
    """Create a VectorStore for the configured FAISS or Milvus backend.

    The caller owns the returned instance and must call close() at shutdown.
    """
    selected = (backend or settings.vector_store_backend).lower()
    print(f"[RAG] 当前使用的向量数据库: {selected}")
    if enable_bm25 and selected != "milvus":
        raise ValueError("Milvus 原生 BM25 仅支持 backend=milvus")
    if selected == "faiss":
        return FaissVectorStore(
            dimension=dimension,
            index_dir=settings.faiss_index_dir,
        )
    if selected == "milvus":
        index_type = settings.milvus_index_type.upper()
        if index_type == "FLAT":
            index_build_params = {}
            search_params = {}
        elif index_type == "IVF_FLAT":
            index_build_params = {"nlist": settings.milvus_ivf_nlist}
            search_params = {"nprobe": settings.milvus_ivf_nprobe}
        elif index_type == "HNSW":
            index_build_params = {
                "M": settings.milvus_hnsw_m,
                "efConstruction": settings.milvus_hnsw_ef_construction,
            }
            search_params = {"ef": settings.milvus_hnsw_ef}
        else:
            raise ValueError(
                "MILVUS_INDEX_TYPE 仅支持 FLAT、IVF_FLAT、HNSW"
            )
        return MilvusVectorStore(
            uri=settings.milvus_uri,
            collection_name=collection_name or settings.milvus_collection_name,
            dimension=dimension,
            enable_bm25=enable_bm25,
            bm25_k1=settings.milvus_bm25_k1,
            bm25_b=settings.milvus_bm25_b,
            metric_type=settings.milvus_metric_type,
            index_type=index_type,
            index_build_params=index_build_params,
            search_params=search_params,
        )
    raise ValueError(f"不支持的向量存储后端：{selected}")
