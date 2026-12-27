from __future__ import annotations

from app.knowledge.chunk_models import ChunkNode
from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTrace,
)
from app.rag.hierarchical import HierarchicalHybridRetriever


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
    instance.root_merge_threshold = 0.8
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
        (["parent"], {"tenant_id": "tenant-a"}),
        (["root"], {}),
    ]


def test_duplicate_leaf_content_does_not_inflate_sibling_merge_ratio():
    first = _candidate("leaf-a", "parent", 1)
    duplicate = first.model_copy(update={
        "chunk": first.chunk.model_copy(update={"chunk_id": "leaf-a-copy"}),
        "rank": 2,
    })
    retriever = _retriever([first, duplicate], _parent(leaf_count=4), threshold=0.5)

    result = retriever.retrieve("query", top_k=3)

    assert [item.chunk.chunk_id for item in result.candidates] == ["leaf-a"]
    assert result.trace.filter_reasons["duplicate_content_candidates"] == 1
    assert result.trace.parameters["duplicate_leaf_candidate_count"] == 1
    assert result.trace.parameters["merged_parent_count"] == 0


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


def _root(parent_count=2):
    return ChunkNode(
        chunk_id="root", document_id="doc", document_version_id="version",
        content="full document root", source="guide.md", chunk_level=1,
        chunk_index=0, content_hash="root-hash", chunker_version="hierarchical-v1",
        parent_chunk_id=None, root_chunk_id="root",
        metadata={"parent_count": parent_count},
    )


def test_l2_candidates_merge_to_l1_after_l3_to_l2():
    candidates = [
        _candidate("leaf-a1", "parent-a", 1),
        _candidate("leaf-a2", "parent-a", 2),
        _candidate("leaf-b1", "parent-b", 3),
        _candidate("leaf-b2", "parent-b", 4),
    ]
    parents = {
        "parent-a": _parent().model_copy(update={
            "chunk_id": "parent-a", "content": "parent a",
            "content_hash": "parent-a-hash",
        }),
        "parent-b": _parent().model_copy(update={
            "chunk_id": "parent-b", "content": "parent b",
            "content_hash": "parent-b-hash",
        }),
        "root": _root(parent_count=2),
    }
    retriever = _retriever(candidates, _parent())
    retriever.parent_store = FakeParentStore(parents)

    result = retriever.retrieve("query", top_k=5)

    assert len(result.candidates) == 1
    assert result.candidates[0].chunk.chunk_id == "root"
    assert result.candidates[0].chunk.chunk_level == 1
    assert result.trace.parameters["merged_l3_to_l2_parent_count"] == 2
    assert result.trace.parameters["merged_l2_to_l1_root_count"] == 1
    assert result.trace.filter_reasons["auto_merged_l3_chunks"] == 4
    assert result.trace.filter_reasons["auto_merged_l2_chunks"] == 2


def test_missing_parent_count_keeps_l2_candidates():
    candidates = [
        _candidate("leaf-a1", "parent-a", 1),
        _candidate("leaf-a2", "parent-a", 2),
        _candidate("leaf-b1", "parent-b", 3),
        _candidate("leaf-b2", "parent-b", 4),
    ]
    parents = {
        "parent-a": _parent().model_copy(update={"chunk_id": "parent-a"}),
        "parent-b": _parent().model_copy(update={"chunk_id": "parent-b"}),
        "root": _root().model_copy(update={"metadata": {}}),
    }
    retriever = _retriever(candidates, _parent())
    retriever.parent_store = FakeParentStore(parents)

    result = retriever.retrieve("query", top_k=5)

    assert {item.chunk.chunk_id for item in result.candidates} == {
        "parent-a", "parent-b"
    }
    assert result.trace.parameters["merged_l2_to_l1_root_count"] == 0



def test_l2_to_l1_requires_stronger_coverage_than_l3_to_l2():
    candidates = [
        _candidate("leaf-a1", "parent-a", 1),
        _candidate("leaf-a2", "parent-a", 2),
        _candidate("leaf-b1", "parent-b", 3),
        _candidate("leaf-b2", "parent-b", 4),
    ]
    parents = {
        "parent-a": _parent().model_copy(update={
            "chunk_id": "parent-a", "content": "parent a",
            "content_hash": "parent-a-hash",
        }),
        "parent-b": _parent().model_copy(update={
            "chunk_id": "parent-b", "content": "parent b",
            "content_hash": "parent-b-hash",
        }),
        "root": _root(parent_count=3),
    }
    retriever = _retriever(candidates, _parent())
    retriever.parent_store = FakeParentStore(parents)
    retriever.root_merge_threshold = 0.8

    result = retriever.retrieve("query", top_k=5)

    # Both L3 groups satisfy the 0.5 L3->L2 threshold, but 2/3
    # retrieved L2 sections do not satisfy the stricter 0.8 L2->L1 threshold.
    assert {item.chunk.chunk_id for item in result.candidates} == {
        "parent-a", "parent-b"
    }
    assert result.trace.parameters["merged_l3_to_l2_parent_count"] == 2
    assert result.trace.parameters["merged_l2_to_l1_root_count"] == 0
    assert result.trace.parameters["root_merge_threshold"] == 0.8
