from __future__ import annotations

from app.knowledge.chunk_models import ChunkNode
from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTrace,
)
from app.rag.hierarchical_retriever import HierarchicalHybridRetriever


def _candidate(chunk_id, parent_id, rank, *, metadata=None):
    chunk = ChunkRecord(
        chunk_id=chunk_id, document_id="doc", document_version_id="version",
        content=f"leaf {chunk_id}", source="guide.md", chunk_index=rank - 1,
        parent_chunk_id=parent_id, root_chunk_id="root", chunk_level=3,
        content_hash=f"hash-{chunk_id}", metadata=metadata or {},
    )
    return RetrievalCandidate(
        chunk=chunk, retriever="hybrid", rank=rank, dense_rank=rank,
        sparse_rank=rank, rrf_score=1 / (60 + rank),
    )


class FakeHybrid:
    def __init__(self, result):
        self.result, self.kwargs, self.closed = result, None, False

    def retrieve(self, query, **kwargs):
        self.kwargs = (query, kwargs)
        return self.result

    def close(self):
        self.closed = True


class FakeParentStore:
    def __init__(self, parents):
        self.parents, self.calls, self.closed = parents, [], False

    def get_many(self, ids, *, filters=None):
        self.calls.append((list(ids), filters))
        return {key: self.parents[key] for key in ids if key in self.parents}

    def upsert(self, nodes):
        raise NotImplementedError

    def delete_document_version(self, document_version_id, *, filters=None):
        raise NotImplementedError

    def close(self):
        self.closed = True


def _parent(leaf_count=2):
    return ChunkNode(
        chunk_id="parent", document_id="doc", document_version_id="version",
        content="combined parent context", source="guide.md", chunk_level=2,
        chunk_index=0, content_hash="parent-hash", chunker_version="hierarchical-v1",
        parent_chunk_id="root", root_chunk_id="root",
        metadata={"leaf_count": leaf_count},
    )


def _result(candidates):
    trace = RetrievalTrace(
        trace_id="leaf-trace", query="query", retrieval_mode="hybrid",
        candidate_count=len(candidates), returned_count=len(candidates),
        filtered_count=0, elapsed_ms=1.0,
    )
    return RetrievalResult(candidates=tuple(candidates), trace=trace)


def _retriever(candidates, parent, *, threshold=0.5):
    instance = HierarchicalHybridRetriever.__new__(HierarchicalHybridRetriever)
    instance.hybrid = FakeHybrid(_result(candidates))
    instance.parent_store = FakeParentStore({"parent": parent})
    instance.leaf_candidate_multiplier = 4
    instance.merge_threshold = threshold
    instance.min_children_to_merge = 2
    return instance


def test_sibling_leaves_merge_to_parent_when_ratio_reaches_threshold():
    candidates = [
        _candidate("leaf-a", "parent", 1, metadata={"tenant_id": "tenant-a"}),
        _candidate("leaf-b", "parent", 2, metadata={"tenant_id": "tenant-a"}),
    ]
    retriever = _retriever(candidates, _parent())

    result = retriever.retrieve("query", top_k=2)

    assert len(result.candidates) == 1
    merged = result.candidates[0]
    assert merged.chunk.chunk_id == "parent"
    assert merged.chunk.chunk_level == 2
    assert merged.retriever == "hierarchical_auto_merge"
    assert merged.rrf_score == sum(item.rrf_score for item in candidates)
    assert result.trace.parameters["merged_parent_count"] == 1
    assert retriever.parent_store.calls == [
        (["parent"], {"tenant_id": "tenant-a"})
    ]


def test_partial_sibling_hits_keep_leaf_context_when_ratio_is_too_low():
    candidates = [
        _candidate("leaf-a", "parent", 1),
        _candidate("leaf-b", "parent", 2),
    ]
    retriever = _retriever(candidates, _parent(leaf_count=5), threshold=0.6)
    result = retriever.retrieve("query", top_k=3)
    assert [item.chunk.chunk_id for item in result.candidates] == ["leaf-a", "leaf-b"]


def test_missing_leaf_count_disables_merge_safely():
    candidates = [
        _candidate("leaf-a", "parent", 1),
        _candidate("leaf-b", "parent", 2),
    ]
    parent = _parent(leaf_count=0).model_copy(update={"metadata": {}})
    retriever = _retriever(candidates, parent)
    result = retriever.retrieve("query", top_k=3)
    assert len(result.candidates) == 2
    assert result.trace.parameters["merged_parent_count"] == 0


def test_parent_reads_keep_scope_and_close_releases_both_adapters():
    candidates = [
        _candidate(
            "leaf-a", "parent", 1,
            metadata={"tenant_id": "tenant-a", "acl_tags": ["engineering"]},
        )
    ]
    retriever = _retriever(candidates, _parent())
    result = retriever.retrieve("query", top_k=2)
    assert result.candidates[0].chunk.chunk_id == "leaf-a"
    assert retriever.parent_store.calls == [
        (["parent"], {"tenant_id": "tenant-a", "acl_tags": ["engineering"]})
    ]
    retriever.close()
    assert retriever.hybrid.closed
    assert retriever.parent_store.closed
