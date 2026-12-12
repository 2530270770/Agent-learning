"""Knowledge-base indexing pipeline shared by FAISS and Milvus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.knowledge.embeddings import EmbeddingModel
from app.rag.retriever import load_and_split
from app.rag.vector_store import VectorRecord
from app.rag.vector_store_factory import create_vector_store


def build_knowledge_base(
    source_dir: str | Path = "data/raw/knowledge",
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    batch_size: int = 64,
    backend: str | None = None,
    embedding_model: EmbeddingModel | None = None,
    reset: bool = True,
) -> dict[str, Any]:
    """Load, split, embed, and write all chunks to the configured VectorStore.

    A rebuild resets the selected backend before inserting the current corpus,
    so removed/renamed source files cannot leave stale chunks behind.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    documents = load_and_split(
        source_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    if not documents:
        raise ValueError(f"没有在 {source_dir} 中找到可用文档")

    encoder = embedding_model or EmbeddingModel()
    store = None
    try:
        first_vectors = encoder.encode_documents(
            [documents[0].page_content]
        )
        dimension = int(first_vectors.shape[1])
        store = create_vector_store(dimension=dimension, backend=backend)
        if reset:
            store.reset()

        inserted = 0
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            if start == 0:
                vectors = first_vectors
                if len(batch) > 1:
                    vectors = encoder.encode_documents(
                        [item.page_content for item in batch]
                    )
            else:
                vectors = encoder.encode_documents(
                    [item.page_content for item in batch]
                )

            records = [
                VectorRecord(
                    id=str(document.metadata["chunk_id"]),
                    embedding=vector.tolist(),
                    payload={
                        **dict(document.metadata),
                        "content": document.page_content,
                    },
                )
                for document, vector in zip(batch, vectors, strict=True)
            ]
            store.add(records)
            inserted += len(records)

        return {
            "backend": (backend or "configured").lower(),
            "source_dir": str(source_dir),
            "chunk_count": len(documents),
            "inserted_count": inserted,
            "embedding_dimension": dimension,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "batch_size": batch_size,
            "reset": reset,
        }
    finally:
        if store is not None:
            store.close()
