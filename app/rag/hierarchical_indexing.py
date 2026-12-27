"""Offline hierarchical indexing: L1/L2 -> PostgreSQL, L3 -> Milvus Dense/Sparse."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import settings
from app.knowledge.chunk_models import ChunkNode
from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.hierarchical_splitter import HierarchicalSplitter
from app.knowledge.loader import iter_documents
from app.rag.contracts import VectorRecord
from app.rag.parent_store import ParentStore, create_parent_store
from app.rag.vector_store import VectorStore, create_vector_store

# ---------------------------------------------------------------------------
# Hierarchy validation and VectorRecord conversion
# ---------------------------------------------------------------------------


def _validate_hierarchy(
    nodes: list[ChunkNode],
) -> tuple[list[ChunkNode], list[ChunkNode]]:
    """Validate parent references within one document before writing it."""
    by_id = {node.chunk_id: node for node in nodes}
    if len(by_id) != len(nodes):
        raise ValueError("HierarchicalSplitter 产生了重复 chunk_id")

    parents = [node for node in nodes if node.chunk_level in (1, 2)]
    leaves = [node for node in nodes if node.chunk_level == 3]
    if not parents or not leaves:
        raise ValueError("分层建库要求每个文档至少存在一个 L1/L2 Parent 和一个 L3 Leaf")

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


def _to_vector_record(node: ChunkNode, vector: Any) -> VectorRecord:
    return VectorRecord(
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


def build_hierarchical_knowledge_base(
    source_dir: str | Path = "data/raw/knowledge",
    *,
    parent_chunk_size: int = 2000,
    leaf_chunk_size: int = 800,
    leaf_chunk_overlap: int = 100,
    batch_size: int | None = None,
    embedding_batch_size: int = 8,
    write_batch_size: int = 32,
    device: str | None = None,
    backend: str | None = None,
    build_bm25: bool = False,
    embedding_model: EmbeddingModel | None = None,
    parent_store: ParentStore | None = None,
    dense_store: VectorStore | None = None,
    sparse_store: VectorStore | None = None,
) -> dict[str, Any]:
    """逐文档切分、逐批编码并立即写入，保留原有全部索引能力。

    batch_size 是旧版兼容参数：传入时同时覆盖 embedding/write 批次。
    新调用建议分别设置 embedding_batch_size 和 write_batch_size。
    各后端通过确定性 chunk ID upsert；跨后端失败时不发布 manifest，
    重跑相同数据可安全补齐。PostgreSQL 与 Milvus 不共享事务。
    """
    if batch_size is not None:
        embedding_batch_size = batch_size
        write_batch_size = batch_size
    if embedding_batch_size <= 0 or write_batch_size <= 0:
        raise ValueError("embedding_batch_size 和 write_batch_size 必须大于 0")

    backend_name = (backend or settings.vector_store_backend).lower()
    if backend_name != "milvus":
        raise ValueError("三级分层建库当前要求 backend=milvus")
    if build_bm25 and backend_name != "milvus":
        raise ValueError("BM25 分层建库仅支持 Milvus")
    if device not in (None, "cpu", "cuda"):
        raise ValueError("device 仅支持 auto(None)、cpu、cuda")

    splitter = HierarchicalSplitter(
        parent_chunk_size=parent_chunk_size,
        leaf_chunk_size=leaf_chunk_size,
        leaf_chunk_overlap=leaf_chunk_overlap,
    )
    print(
        f"[Build] 初始化 Embedding 模型（device={device or 'auto'}, "
        f"embedding_batch_size={embedding_batch_size}, "
        f"write_batch_size={write_batch_size}）",
        flush=True,
    )
    encoder = embedding_model or EmbeddingModel(device=device)

    owned_parent = parent_store is None
    owned_dense = dense_store is None
    owned_sparse = build_bm25 and sparse_store is None
    parents_adapter = parent_store
    dense_adapter = dense_store
    sparse_adapter = sparse_store if build_bm25 else None

    document_count = 0
    node_count = l1_count = l2_count = l3_count = 0
    inserted_parent_count = inserted_leaf_count = 0
    dimension: int | None = None
    version_ids: set[str] = set()
    pending_records: list[VectorRecord] = []
    embedding_batch_number = 0

    def ensure_vector_stores(vector_dimension: int) -> None:
        nonlocal dense_adapter, sparse_adapter
        if dense_adapter is None:
            dense_adapter = create_vector_store(
                dimension=vector_dimension,
                backend="milvus",
                collection_name=settings.milvus_hierarchical_collection_name,
            )
        if build_bm25 and sparse_adapter is None:
            sparse_adapter = create_vector_store(
                dimension=vector_dimension,
                backend="milvus",
                collection_name=settings.milvus_hierarchical_sparse_collection_name,
                enable_bm25=True,
            )

    def write_records(records: list[VectorRecord]) -> None:
        nonlocal inserted_leaf_count
        if not records:
            return
        assert dense_adapter is not None
        dense_adapter.update(records)
        if sparse_adapter is not None:
            sparse_adapter.update(records)
        inserted_leaf_count += len(records)
        print(
            f"[Build] 已写入 Dense{' + BM25' if sparse_adapter is not None else ''}: "
            f"{inserted_leaf_count} 条",
            flush=True,
        )

    try:
        if parents_adapter is None:
            parents_adapter = create_parent_store()

        print("[Build] 1/4 逐文档加载与 L1/L2/L3 切分", flush=True)
        for document in iter_documents(source_dir):
            document_count += 1
            nodes = splitter.split_document(document)
            if not nodes:
                continue
            parents, leaves = _validate_hierarchy(nodes)

            # 先写父节点，确保随后写入的 L3 引用已有 Parent。
            parents_adapter.upsert(parents)
            inserted_parent_count += len(parents)
            node_count += len(nodes)
            l1_count += sum(node.chunk_level == 1 for node in nodes)
            l2_count += sum(node.chunk_level == 2 for node in nodes)
            l3_count += len(leaves)
            version_ids.update(node.document_version_id for node in nodes)

            print(
                f"[Build] 文档 {document_count}: Parent={len(parents)}, "
                f"Leaf={len(leaves)}；累计 L3={l3_count}",
                flush=True,
            )

            for start in range(0, len(leaves), embedding_batch_size):
                leaf_batch = leaves[start : start + embedding_batch_size]
                vectors = encoder.encode_documents(
                    [node.content for node in leaf_batch],
                    batch_size=embedding_batch_size,
                )
                if vectors.ndim != 2 or vectors.shape[0] != len(leaf_batch):
                    raise ValueError("Embedding 模型返回了无效的向量矩阵")
                if dimension is None:
                    dimension = int(vectors.shape[1])
                    ensure_vector_stores(dimension)
                elif int(vectors.shape[1]) != dimension:
                    raise ValueError("Embedding 模型返回了不一致的向量维度")

                batch_records = [
                    _to_vector_record(node, vector)
                    for node, vector in zip(leaf_batch, vectors, strict=True)
                ]
                pending_records.extend(batch_records)
                embedding_batch_number += 1
                print(
                    f"[Build] Embedding 批次 {embedding_batch_number}: "
                    f"{len(leaf_batch)} 条",
                    flush=True,
                )

                while len(pending_records) >= write_batch_size:
                    write_records(pending_records[:write_batch_size])
                    del pending_records[:write_batch_size]

            # 当前文档处理完成后释放节点引用，再读取下一份文档。
            del nodes, parents, leaves

        if document_count == 0 or l3_count == 0 or dimension is None:
            raise ValueError(f"没有在 {source_dir} 中找到可构建的 L3 知识内容")

        write_records(pending_records)
        pending_records.clear()

        print("[Build] 2/4 向量批次已写入，开始 Flush", flush=True)
        for adapter in (dense_adapter, sparse_adapter):
            flush = getattr(adapter, "flush", None)
            if callable(flush):
                flush()

        print("[Build] 3/4 写入构建 Manifest", flush=True)
        manifest_dir = Path("data/index")
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / "hierarchical_milvus_manifest.json"
        manifest = {
            "backend": "milvus",
            "dense_collection": settings.milvus_hierarchical_collection_name,
            "sparse_collection": (
                settings.milvus_hierarchical_sparse_collection_name
                if build_bm25 else None
            ),
            "parent_store": "postgresql",
            "source_dir": str(source_dir),
            "chunker_version": splitter.chunker_version,
            "parent_chunk_size": parent_chunk_size,
            "leaf_chunk_size": leaf_chunk_size,
            "chunk_length_unit": "tokens",
            "tokenizer": "BAAI/bge-small-zh-v1.5",
            "leaf_chunk_overlap": leaf_chunk_overlap,
            "embedding_model": "BAAI/bge-small-zh-v1.5",
            "embedding_dimension": dimension,
            "embedding_batch_size": embedding_batch_size,
            "write_batch_size": write_batch_size,
            "device": device or "auto",
            "document_count": document_count,
            "document_version_ids": sorted(version_ids),
            "node_count": node_count,
            "l1_count": l1_count,
            "l2_count": l2_count,
            "l3_count": l3_count,
            "bm25_enabled": build_bm25,
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("[Build] 4/4 构建完成", flush=True)
        return {
            **manifest,
            "inserted_parent_count": inserted_parent_count,
            "inserted_leaf_count": inserted_leaf_count,
            "manifest_path": str(manifest_path),
        }
    finally:
        if owned_dense and dense_adapter is not None:
            dense_adapter.close()
        if owned_sparse and sparse_adapter is not None:
            sparse_adapter.close()
        if owned_parent and parents_adapter is not None:
            parents_adapter.close()
