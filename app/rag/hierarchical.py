"""Hierarchical knowledge indexing and L3-to-L1 auto-merging retrieval."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

from app.config import settings
from app.knowledge.chunk_models import ChunkNode
from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.hierarchical_splitter import HierarchicalSplitter
from app.knowledge.loader import iter_documents
from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTraceCandidate,
    VectorRecord,
)
from app.rag.hybrid import HybridRetriever
from app.rag.interfaces import DenseRetriever, build_retrieval_trace
from app.rag.parent_store import ParentStore, create_parent_store
from app.rag.retrievers import MilvusSparseRetriever
from app.rag.vector_store import VectorStore, create_vector_store

_PARENT_FILTER_KEYS = {
    "document_id", "document_version_id", "source", "tenant_id",
    "user_id", "owner_id", "knowledge_base_id", "acl_tags",
}


# ---------------------------------------------------------------------------
# Online retrieval: L3 recall -> L2/L1 auto-merging
# ---------------------------------------------------------------------------


class HierarchicalHybridRetriever:
    """Retrieve L3 leaves with Dense+BM25, then merge sibling leaves to L2."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: MilvusSparseRetriever,
        parent_store: ParentStore,
        *,
        rrf_k: int = 60,
        candidate_multiplier: int = 2,
        leaf_candidate_multiplier: int = 4,
        merge_threshold: float = 0.5,
        min_children_to_merge: int = 2,
    ) -> None:
        if (
            isinstance(leaf_candidate_multiplier, bool)
            or not isinstance(leaf_candidate_multiplier, int)
            or leaf_candidate_multiplier < 1
        ):
            raise ValueError("leaf_candidate_multiplier 必须是正整数")
        if not 0 < merge_threshold <= 1:
            raise ValueError("merge_threshold 必须在 (0, 1] 之间")
        if min_children_to_merge < 2:
            raise ValueError("min_children_to_merge 必须大于等于 2")
        self.hybrid = HybridRetriever(
            dense_retriever, sparse_retriever,
            rrf_k=rrf_k, candidate_multiplier=candidate_multiplier,
        )
        self.parent_store = parent_store
        self.leaf_candidate_multiplier = leaf_candidate_multiplier
        self.merge_threshold = merge_threshold
        self.min_children_to_merge = min_children_to_merge

    @staticmethod
    def _parent_filters(metadata: Mapping[str, Any]) -> dict[str, object]:
        filters: dict[str, object] = {}
        for key in _PARENT_FILTER_KEYS:
            value = metadata.get(key)
            if value is None:
                continue
            if key == "acl_tags":
                value = [value] if isinstance(value, str) else list(value)
                if not value:
                    continue
            filters[key] = value
        return filters

    @staticmethod
    def _scope_key(filters: Mapping[str, object]) -> tuple:
        return tuple(
            (key, tuple(value) if isinstance(value, list) else value)
            for key, value in sorted(filters.items())
        )

    @staticmethod
    def _to_chunk_record(node: ChunkNode) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=node.chunk_id,
            document_id=node.document_id,
            document_version_id=node.document_version_id,
            content=node.content,
            source=node.source,
            chunk_index=node.chunk_index,
            page=node.page,
            section_path=node.section_path,
            parent_chunk_id=node.parent_chunk_id,
            root_chunk_id=node.root_chunk_id,
            chunk_level=node.chunk_level,
            content_hash=node.content_hash,
            metadata={
                **node.metadata,
                "chunk_id": node.chunk_id,
                "chunk_level": node.chunk_level,
                "parent_chunk_id": node.parent_chunk_id,
                "root_chunk_id": node.root_chunk_id,
            },
        )

    def _load_parents(
        self, candidates: tuple[RetrievalCandidate, ...]
    ) -> dict[tuple, ChunkNode]:
        grouped: dict[tuple, dict[str, object]] = {}
        for candidate in candidates:
            parent_id = candidate.chunk.parent_chunk_id
            if not parent_id:
                continue
            filters = self._parent_filters(candidate.chunk.metadata)
            key = self._scope_key(filters)
            entry = grouped.setdefault(key, {"filters": filters, "ids": []})
            ids = entry["ids"]
            if parent_id not in ids:
                ids.append(parent_id)
        parents: dict[tuple, ChunkNode] = {}
        for scope_key, entry in grouped.items():
            found = self.parent_store.get_many(
                entry["ids"], filters=entry["filters"]
            )
            parents.update(
                {(scope_key, chunk_id): node for chunk_id, node in found.items()}
            )
        return parents

    def _merge_one_level(
        self,
        candidates: list[RetrievalCandidate],
        *,
        child_level: int,
        expected_children_key: str,
        stage_name: str,
    ) -> tuple[list[RetrievalCandidate], list[dict[str, int | float | str]], int]:
        """Merge sibling nodes at one level into their immediate parent."""
        children = tuple(
            item for item in candidates if item.chunk.chunk_level == child_level
        )
        if not children:
            return candidates, [], 0

        parents = self._load_parents(children)
        children_by_parent: dict[tuple, list[RetrievalCandidate]] = defaultdict(list)
        for candidate in children:
            parent_id = candidate.chunk.parent_chunk_id
            if not parent_id:
                continue
            scope_key = self._scope_key(
                self._parent_filters(candidate.chunk.metadata)
            )
            parent_key = (scope_key, parent_id)
            if parent_key in parents:
                children_by_parent[parent_key].append(candidate)

        merged_child_keys: set[tuple[tuple, str]] = set()
        merged_candidates: list[RetrievalCandidate] = []
        merge_stats: list[dict[str, int | float | str]] = []
        for parent_key, siblings in children_by_parent.items():
            parent = parents[parent_key]
            expected = parent.metadata.get(expected_children_key)
            if (
                isinstance(expected, bool)
                or not isinstance(expected, int)
                or expected <= 0
            ):
                continue
            unique = {item.chunk.chunk_id: item for item in siblings}
            count = len(unique)
            ratio = min(count / expected, 1.0)
            if count < self.min_children_to_merge or ratio < self.merge_threshold:
                continue

            items = list(unique.values())
            merged_child_keys.update((parent_key[0], chunk_id) for chunk_id in unique)
            score = sum(item.rrf_score or 0.0 for item in items)
            dense_ranks = [x.dense_rank for x in items if x.dense_rank]
            sparse_ranks = [x.sparse_rank for x in items if x.sparse_rank]
            merged_candidates.append(
                RetrievalCandidate(
                    chunk=self._to_chunk_record(parent),
                    retriever="hierarchical_auto_merge",
                    rank=min(x.rank for x in items),
                    dense_rank=min(dense_ranks) if dense_ranks else None,
                    sparse_rank=min(sparse_ranks) if sparse_ranks else None,
                    rrf_score=score,
                )
            )
            merge_stats.append(
                {
                    "stage": stage_name,
                    "parent_chunk_id": parent.chunk_id,
                    "retrieved_children": count,
                    "expected_children": expected,
                    "ratio": ratio,
                }
            )

        remaining = [
            item for item in candidates
            if (
                self._scope_key(self._parent_filters(item.chunk.metadata)),
                item.chunk.chunk_id,
            ) not in merged_child_keys
        ]
        return remaining + merged_candidates, merge_stats, len(merged_child_keys)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict | None = None,
        min_score: float | None = 0.40,
    ) -> RetrievalResult:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k 必须是正整数")
        started = perf_counter()
        leaf_pool_size = top_k * self.leaf_candidate_multiplier
        leaf_result = self.hybrid.retrieve(
            query, top_k=leaf_pool_size, filters=filters, min_score=min_score
        )

        # Stage 1: merge L3 leaf siblings into L2 parent chunks.
        after_l3_merge, l3_stats, merged_l3_count = self._merge_one_level(
            list(leaf_result.candidates),
            child_level=3,
            expected_children_key="leaf_count",
            stage_name="L3_to_L2",
        )
        # Stage 2: merge the resulting L2 candidates into L1 document roots.
        # L3 leaves that did not meet the first-stage threshold remain unchanged.
        final_candidates, l2_stats, merged_l2_count = self._merge_one_level(
            after_l3_merge,
            child_level=2,
            expected_children_key="parent_count",
            stage_name="L2_to_L1",
        )

        final_scored = [
            (item, item.rrf_score or 0.0) for item in final_candidates
        ]
        final_scored.sort(
            key=lambda pair: (-pair[1], pair[0].rank, pair[0].chunk.chunk_id)
        )
        selected = final_scored[:top_k]
        output = tuple(
            candidate.model_copy(update={"rank": rank})
            for rank, (candidate, _) in enumerate(selected, start=1)
        )
        trace_candidates = [
            RetrievalTraceCandidate(
                chunk_id=candidate.chunk.chunk_id,
                rank=rank,
                raw_score=candidate.rrf_score,
                accepted=True,
            )
            for rank, (candidate, _) in enumerate(selected, start=1)
        ]
        all_merge_stats = l3_stats + l2_stats
        trace = build_retrieval_trace(
            query=query,
            candidate_count=len(final_scored),
            returned_count=len(output),
            elapsed_ms=(perf_counter() - started) * 1000,
            candidates=trace_candidates,
            filter_reasons={
                "auto_merged_l3_chunks": merged_l3_count,
                "auto_merged_l2_chunks": merged_l2_count,
                "beyond_final_top_k": max(len(final_scored) - len(output), 0),
            },
            retrieval_mode="hierarchical_hybrid",
            parameters={
                **leaf_result.trace.parameters,
                "leaf_candidate_pool": leaf_pool_size,
                "leaf_candidate_count": len(leaf_result.candidates),
                "merge_threshold": self.merge_threshold,
                "min_children_to_merge": self.min_children_to_merge,
                "merged_l3_to_l2_parent_count": len(l3_stats),
                "merged_l2_to_l1_root_count": len(l2_stats),
                "merged_parent_count": len(all_merge_stats),
                "merged_parent_details": all_merge_stats,
                "parent_store": "postgresql",
            },
        )
        return RetrievalResult(candidates=output, trace=trace)

    def close(self) -> None:
        self.hybrid.close()
        self.parent_store.close()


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


# ---------------------------------------------------------------------------
# Offline indexing: L1/L2 -> ParentStore, L3 -> Milvus Dense/Sparse
# ---------------------------------------------------------------------------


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
    leaf_chunk_size: int = 450,
    leaf_chunk_overlap: int = 64,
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
