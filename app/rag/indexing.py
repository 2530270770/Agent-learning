"""Knowledge-base indexing pipeline shared by FAISS and Milvus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import settings
from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.pipeline import load_and_split
from app.rag.vector_store import VectorRecord
from app.rag.vector_store_factory import create_vector_store


def build_knowledge_base(
    source_dir: str | Path = "data/raw/knowledge",
    *,
    chunk_size: int = 450,
    chunk_overlap: int = 64,
    batch_size: int = 64,
    backend: str | None = None,
    collection_name: str | None = None,
    enable_bm25: bool = False,
    embedding_model: EmbeddingModel | None = None,
    reset: bool = True,
) -> dict[str, Any]:
    """Load, split, embed, and write all chunks to the configured VectorStore."""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    backend_name = (backend or settings.vector_store_backend).lower()
    if backend_name not in {"faiss", "milvus"}:
        raise ValueError(f"不支持的向量存储后端：{backend_name}")
    if enable_bm25 and backend_name != "milvus":
        raise ValueError("BM25 构建仅支持 Milvus 后端")

    documents = load_and_split(
        source_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    if not documents:
        raise ValueError(f"没有在 {source_dir} 中找到可用文档")

    import json

    encoder = embedding_model or EmbeddingModel()
    records: list[VectorRecord] = []
    dimension: int | None = None

    # Finish embedding before clearing the live index.
    for start in range(0, len(documents), batch_size):
        batch = documents[start : start + batch_size]
        vectors = encoder.encode_documents([item.page_content for item in batch])
        if dimension is None:
            dimension = int(vectors.shape[1])
        elif int(vectors.shape[1]) != dimension:
            raise ValueError("Embedding 模型在同一批构建中返回了不一致的向量维度")
        records.extend(
            VectorRecord(
                id=str(document.metadata["chunk_id"]),
                embedding=vector.tolist(),
                payload={
                    **dict(document.metadata),
                    "content": document.page_content,
                },
            )
            for document, vector in zip(batch, vectors, strict=True)
        )

    if dimension is None:
        raise ValueError("没有生成任何 Embedding")

    store = None
    try:
        store = create_vector_store(
            dimension=dimension, backend=backend_name,
            collection_name=collection_name, enable_bm25=enable_bm25,
        )
        if reset:
            store.reset()

        inserted = 0
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            store.add(batch)
            inserted += len(batch)

        # Flush once after all batches; this makes the completed Milvus build
        # visible to subsequent queries before the indexing process exits.
        flush = getattr(store, "flush", None)
        if callable(flush):
            flush()

        manifest_dir = (
            Path(settings.faiss_index_dir)
            if backend_name == "faiss"
            else Path("data/index")
        )
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = (
            manifest_dir / "index_manifest.json"
            if backend_name == "faiss"
            else manifest_dir / f"milvus_{collection_name or settings.milvus_collection_name}_manifest.json"
        )
        manifest = {
            "backend": backend_name,
            "collection_name": (
                collection_name or settings.milvus_collection_name
                if backend_name == "milvus" else None
            ),
            "bm25_enabled": enable_bm25,
            "bm25_k1": settings.milvus_bm25_k1 if enable_bm25 else None,
            "bm25_b": settings.milvus_bm25_b if enable_bm25 else None,
            "metric_type": store.metric_type,
            "source_dir": str(source_dir),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunker_version": f"recursive-token-v2:bge-small-zh-v1.5:{chunk_size}:{chunk_overlap}",
            "split_strategy": "markdown_heading_aware_recursive",
            "length_unit": "tokens",
            "tokenizer": "BAAI/bge-small-zh-v1.5",
            "embedding_model": "BAAI/bge-small-zh-v1.5",
            "embedding_dimension": dimension,
            "document_normalization": "L2",
            "query_normalization": "L2",
            "query_instruction": EmbeddingModel.QUERY_INSTRUCTION,
            "chunk_count": len(records),
            "identity_schema_version": 1,
            "reset": reset,
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "backend": backend_name,
            "source_dir": str(source_dir),
            "chunk_count": len(documents),
            "inserted_count": inserted,
            "embedding_dimension": dimension,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "batch_size": batch_size,
            "reset": reset,
            "manifest_path": str(manifest_path),
        }
    finally:
        if store is not None:
            store.close()
