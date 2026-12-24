"""Build a hierarchical L1/L2/L3 index without changing the flat pipeline.

PostgreSQL stores L1/L2 context nodes. Milvus stores L3 dense candidates and,
optionally, a separate BM25-enabled collection for sparse retrieval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import settings
from app.knowledge.chunk_models import ChunkNode
from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.hierarchical_splitter import HierarchicalSplitter
from app.knowledge.loader import load_documents
from app.rag.parent_store import ParentStore
from app.rag.parent_store_factory import create_parent_store
from app.rag.vector_store import VectorRecord, VectorStore
from app.rag.vector_store_factory import create_vector_store


def _validate_hierarchy(
    nodes: list[ChunkNode],
) -> tuple[list[ChunkNode], list[ChunkNode]]:
    """Validate all parent references before writing either backend."""
    by_id = {node.chunk_id: node for node in nodes}
    if len(by_id) != len(nodes):
        raise ValueError("HierarchicalSplitter 产生了重复 chunk_id")

    parents = [node for node in nodes if node.chunk_level in (1, 2)]
    leaves = [node for node in nodes if node.chunk_level == 3]
    if not parents or not leaves:
        raise ValueError("分层建库要求至少存在一个 L1/L2 Parent 和一个 L3 Leaf")

    for node in nodes:
        if node.chunk_level == 1:
            if node.parent_chunk_id is not None or node.root_chunk_id != node.chunk_id:
                raise ValueError(f"非法 L1 节点：{node.chunk_id}")
            continue
        parent = by_id.get(node.parent_chunk_id or "")
        expected_level = 1 if node.chunk_level == 2 else 2
        if parent is None or parent.chunk_level != expected_level:
            raise ValueError(
                f"节点 {node.chunk_id} 缺少合法的 L{expected_level} Parent"
            )
        if parent.document_version_id != node.document_version_id:
            raise ValueError(
                f"节点 {node.chunk_id} 与 Parent 的 document_version 不一致"
            )
        if parent.root_chunk_id != node.root_chunk_id:
            raise ValueError(
                f"节点 {node.chunk_id} 与 Parent 的 root_chunk_id 不一致"
            )
    return parents, leaves


def build_hierarchical_knowledge_base(
    source_dir: str | Path = "data/raw/knowledge",
    *,
    parent_chunk_size: int = 2000,
    leaf_chunk_size: int = 500,
    leaf_chunk_overlap: int = 80,
    batch_size: int = 64,
    backend: str | None = None,
    build_bm25: bool = False,
    embedding_model: EmbeddingModel | None = None,
    parent_store: ParentStore | None = None,
    dense_store: VectorStore | None = None,
    sparse_store: VectorStore | None = None,
) -> dict[str, Any]:
    """Build a versioned hierarchy; the existing flat builder is untouched.

    Writes are idempotent upserts by deterministic chunk IDs. PostgreSQL and
    Milvus do not share a transaction: on a backend failure this function
    raises and does not publish a manifest. Re-running the same build safely
    upserts the same IDs and completes the missing stage.
    """
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")
    backend_name = (backend or settings.vector_store_backend).lower()
    if backend_name != "milvus":
        raise ValueError("三级分层建库当前要求 backend=milvus")
    if build_bm25 and backend_name != "milvus":
        raise ValueError("BM25 分层建库仅支持 Milvus")

    documents = load_documents(source_dir)
    if not documents:
        raise ValueError(f"没有在 {source_dir} 中找到可用文档")

    splitter = HierarchicalSplitter(
        parent_chunk_size=parent_chunk_size,
        leaf_chunk_size=leaf_chunk_size,
        leaf_chunk_overlap=leaf_chunk_overlap,
    )
    nodes = splitter.split_documents(documents)
    parents, leaves = _validate_hierarchy(nodes)

    encoder = embedding_model or EmbeddingModel()
    records: list[VectorRecord] = []
    dimension: int | None = None
    for start in range(0, len(leaves), batch_size):
        batch = leaves[start : start + batch_size]
        vectors = encoder.encode_documents([node.content for node in batch])
        if dimension is None:
            dimension = int(vectors.shape[1])
        elif int(vectors.shape[1]) != dimension:
            raise ValueError("Embedding 模型返回了不一致的向量维度")
        records.extend(
            VectorRecord(
                id=node.chunk_id,
                embedding=vector.tolist(),
                payload={
                    **node.metadata,
                    "chunk_id": node.chunk_id,
                    "document_id": node.document_id,
                    "document_version_id": node.document_version_id,
                    "content": node.content,
                    "source": node.source,
                    "chunk_level": node.chunk_level,
                    "chunk_index": node.chunk_index,
                    "parent_chunk_id": node.parent_chunk_id,
                    "root_chunk_id": node.root_chunk_id,
                    "content_hash": node.content_hash,
                    "chunker_version": node.chunker_version,
                    "page": node.page,
                    "section_path": node.section_path,
                    "tenant_id": node.tenant_id,
                    "user_id": node.user_id,
                    "owner_id": node.owner_id,
                    "knowledge_base_id": node.knowledge_base_id,
                    "acl_tags": list(node.acl_tags),
                },
            )
            for node, vector in zip(batch, vectors, strict=True)
        )
    if dimension is None or not records:
        raise ValueError("没有生成可写入 Milvus 的 L3 Embedding")

    owned_parent = parent_store is None
    owned_dense = dense_store is None
    owned_sparse = build_bm25 and sparse_store is None
    parents_adapter = parent_store
    dense_adapter = dense_store
    sparse_adapter = sparse_store if build_bm25 else None
    try:
        if parents_adapter is None:
            parents_adapter = create_parent_store()
        if dense_adapter is None:
            dense_adapter = create_vector_store(
                dimension=dimension,
                backend="milvus",
                collection_name=settings.milvus_hierarchical_collection_name,
            )
        if build_bm25 and sparse_adapter is None:
            sparse_adapter = create_vector_store(
                dimension=dimension,
                backend="milvus",
                collection_name=settings.milvus_hierarchical_sparse_collection_name,
                enable_bm25=True,
            )

        # Parent FK is deferred, so the complete L1/L2 batch is one transaction.
        parents_adapter.upsert(parents)
        # update() maps to Milvus upsert and makes deterministic reruns safe.
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            dense_adapter.update(batch)
            if sparse_adapter is not None:
                sparse_adapter.update(batch)

        for adapter in (dense_adapter, sparse_adapter):
            flush = getattr(adapter, "flush", None)
            if callable(flush):
                flush()

        manifest_dir = Path("data/index")
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / "hierarchical_milvus_manifest.json"
        version_ids = sorted({node.document_version_id for node in nodes})
        manifest = {
            "backend": "milvus",
            "dense_collection": settings.milvus_hierarchical_collection_name,
            "sparse_collection": (
                settings.milvus_hierarchical_sparse_collection_name
                if build_bm25
                else None
            ),
            "parent_store": "postgresql",
            "source_dir": str(source_dir),
            "chunker_version": splitter.chunker_version,
            "parent_chunk_size": parent_chunk_size,
            "leaf_chunk_size": leaf_chunk_size,
            "leaf_chunk_overlap": leaf_chunk_overlap,
            "embedding_model": "BAAI/bge-small-zh-v1.5",
            "embedding_dimension": dimension,
            "document_version_ids": version_ids,
            "node_count": len(nodes),
            "l1_count": sum(node.chunk_level == 1 for node in nodes),
            "l2_count": sum(node.chunk_level == 2 for node in nodes),
            "l3_count": len(leaves),
            "bm25_enabled": build_bm25,
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            **manifest,
            "inserted_parent_count": len(parents),
            "inserted_leaf_count": len(records),
            "manifest_path": str(manifest_path),
        }
    finally:
        if owned_dense and dense_adapter is not None:
            dense_adapter.close()
        if owned_sparse and sparse_adapter is not None:
            sparse_adapter.close()
        if owned_parent and parents_adapter is not None:
            parents_adapter.close()
