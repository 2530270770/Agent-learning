"""Tests for hierarchical chunk contracts and deterministic splitting."""

import pytest

from app.knowledge.chunk_models import ChunkNode
from app.knowledge.hierarchical_splitter import HierarchicalSplitter
from app.knowledge.loader import KnowledgeDocument


def _document(content: str, source: str = "guide.md") -> KnowledgeDocument:
    return KnowledgeDocument(
        content=content,
        metadata={
            "source": source,
            "tenant_id": "tenant-a",
            "owner_id": "user-a",
            "knowledge_base_id": "kb-a",
            "acl_tags": ["engineering"],
        },
    )


def test_splitter_builds_l1_l2_l3_relationships():
    text = (
        "# Intro\n\n"
        + ("Introduction content. " * 50)
        + "\n\n# Details\n\n"
        + ("Detailed content. " * 80)
    )
    nodes = HierarchicalSplitter(
        parent_chunk_size=500,
        leaf_chunk_size=120,
        leaf_chunk_overlap=20,
    ).split_documents([_document(text)])

    roots = [node for node in nodes if node.chunk_level == 1]
    parents = [node for node in nodes if node.chunk_level == 2]
    leaves = [node for node in nodes if node.chunk_level == 3]

    assert len(roots) == 1
    assert len(parents) >= 2
    assert len(leaves) > len(parents)
    root = roots[0]
    assert root.root_chunk_id == root.chunk_id
    assert root.parent_chunk_id is None
    assert root.metadata["parent_count"] == len(parents)

    parent_ids = {node.chunk_id for node in parents}
    for parent in parents:
        assert parent.parent_chunk_id == root.chunk_id
        assert parent.root_chunk_id == root.chunk_id
    for parent in parents:
        child_count = sum(leaf.parent_chunk_id == parent.chunk_id for leaf in leaves)
        assert parent.metadata["leaf_count"] == child_count
    for leaf in leaves:
        assert leaf.parent_chunk_id in parent_ids
        assert leaf.root_chunk_id == root.chunk_id
        assert leaf.is_leaf


def test_splitter_preserves_scope_and_section_metadata():
    nodes = HierarchicalSplitter(
        parent_chunk_size=300,
        leaf_chunk_size=100,
        leaf_chunk_overlap=10,
    ).split_documents([_document("# Security\n\n" + "ACL policy. " * 30)])

    leaf = next(node for node in nodes if node.chunk_level == 3)
    assert leaf.tenant_id == "tenant-a"
    assert leaf.owner_id == "user-a"
    assert leaf.knowledge_base_id == "kb-a"
    assert leaf.acl_tags == ("engineering",)
    assert leaf.section_path == "Security"
    assert leaf.metadata["parent_chunk_id"] == leaf.parent_chunk_id


def test_splitter_ids_are_reproducible_and_versioned():
    source = _document("# Guide\n\nStable content. " * 20)
    splitter = HierarchicalSplitter(
        parent_chunk_size=300,
        leaf_chunk_size=100,
        leaf_chunk_overlap=10,
    )
    first = splitter.split_documents([source])
    second = splitter.split_documents([source])

    assert [node.chunk_id for node in first] == [node.chunk_id for node in second]
    changed = splitter.split_documents([_document("# Guide\n\nChanged content. " * 20)])
    assert first[0].document_id == changed[0].document_id
    assert first[0].document_version_id != changed[0].document_version_id
    assert first[0].chunk_id != changed[0].chunk_id


def test_l1_contract_rejects_invalid_root_relationship():
    with pytest.raises(ValueError):
        ChunkNode(
            chunk_id="chunk-a",
            document_id="doc-a",
            document_version_id="ver-a",
            content="root",
            source="guide.txt",
            chunk_level=1,
            chunk_index=0,
            content_hash="hash",
            chunker_version="v1",
            root_chunk_id="not-self",
        )


def test_splitter_validates_chunk_sizes():
    with pytest.raises(ValueError):
        HierarchicalSplitter(parent_chunk_size=100, leaf_chunk_size=200)
    with pytest.raises(ValueError):
        HierarchicalSplitter(
            parent_chunk_size=500,
            leaf_chunk_size=100,
            leaf_chunk_overlap=100,
        )
