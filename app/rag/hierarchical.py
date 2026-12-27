"""Online hierarchical hybrid retrieval with L3-to-L1 auto-merging."""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter
from typing import Any, Mapping

from app.knowledge.chunk_models import ChunkNode
from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTraceCandidate,
    deduplicate_candidates_by_content,
)
from app.rag.hybrid import HybridRetriever
from app.rag.interfaces import DenseRetriever, build_retrieval_trace
from app.rag.parent_store import ParentStore
from app.rag.retrievers import MilvusSparseRetriever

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
        root_merge_threshold: float = 0.8,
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
        if not 0 < root_merge_threshold <= 1:
            raise ValueError("root_merge_threshold 必须在 (0, 1] 之间")
        if min_children_to_merge < 2:
            raise ValueError("min_children_to_merge 必须大于等于 2")
        self.hybrid = HybridRetriever(
            dense_retriever, sparse_retriever,
            rrf_k=rrf_k, candidate_multiplier=candidate_multiplier,
        )
        self.parent_store = parent_store
        self.leaf_candidate_multiplier = leaf_candidate_multiplier
        self.merge_threshold = merge_threshold
        self.root_merge_threshold = root_merge_threshold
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
        merge_threshold: float | None = None,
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

        threshold = self.merge_threshold if merge_threshold is None else merge_threshold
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
            if count < self.min_children_to_merge or ratio < threshold:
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

        # Remove duplicate leaf records before sibling counts are used for auto-merging.
        unique_leaves, duplicate_leaf_count = deduplicate_candidates_by_content(
            leaf_result.candidates
        )

        # Stage 1: merge L3 leaf siblings into L2 parent chunks.
        after_l3_merge, l3_stats, merged_l3_count = self._merge_one_level(
            list(unique_leaves),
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
            merge_threshold=self.root_merge_threshold,
        )

        unique_final_candidates, duplicate_final_count = (
            deduplicate_candidates_by_content(final_candidates)
        )
        duplicate_count = duplicate_leaf_count + duplicate_final_count
        final_scored = [
            (item, item.rrf_score or 0.0) for item in unique_final_candidates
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
            candidate_count=len(final_scored) + duplicate_count,
            returned_count=len(output),
            elapsed_ms=(perf_counter() - started) * 1000,
            candidates=trace_candidates,
            filter_reasons={
                "duplicate_content_candidates": duplicate_count,
                "auto_merged_l3_chunks": merged_l3_count,
                "auto_merged_l2_chunks": merged_l2_count,
                "beyond_final_top_k": max(len(final_scored) - len(output), 0),
            },
            retrieval_mode="hierarchical_hybrid",
            parameters={
                **leaf_result.trace.parameters,
                "leaf_candidate_pool": leaf_pool_size,
                "leaf_candidate_count": len(leaf_result.candidates),
                "unique_leaf_candidate_count": len(unique_leaves),
                "duplicate_leaf_candidate_count": duplicate_leaf_count,
                "duplicate_final_candidate_count": duplicate_final_count,
                "merge_threshold": self.merge_threshold,
                "root_merge_threshold": self.root_merge_threshold,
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
