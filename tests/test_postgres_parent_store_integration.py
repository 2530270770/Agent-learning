from __future__ import annotations

import os
import uuid

import pytest

from app.knowledge.hierarchical_splitter import HierarchicalSplitter
from app.knowledge.loader import KnowledgeDocument
from app.rag.parent_store_factory import create_parent_store


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_INTEGRATION") != "1",
    reason="set RUN_POSTGRES_INTEGRATION=1 to run against a real PostgreSQL",
)


def test_postgres_parent_store_real_upsert_get_and_delete():
    source = f"postgres-integration-{uuid.uuid4().hex}.txt"
    nodes = HierarchicalSplitter(
        parent_chunk_size=300,
        leaf_chunk_size=100,
        leaf_chunk_overlap=10,
    ).split_documents(
        [
            KnowledgeDocument(
                content="Parent store integration test. " * 50,
                metadata={"source": source},
            )
        ]
    )
    parents = [node for node in nodes if node.chunk_level in (1, 2)]
    store = create_parent_store()
    version_id = nodes[0].document_version_id
    try:
        store.upsert(parents)
        loaded = store.get_many([node.chunk_id for node in parents])
        assert set(loaded) == {node.chunk_id for node in parents}
        assert all(loaded[node.chunk_id].content == node.content for node in parents)
        assert store.delete_document_version(version_id) == len(parents)
        assert store.get_many([node.chunk_id for node in parents]) == {}
    finally:
        # Keep the test safe if an assertion fails before the explicit delete.
        store.delete_document_version(version_id)
        store.close()
