"""Contract tests for ParentStore and PostgreSQL adapter unit tests."""
from __future__ import annotations

from contextlib import contextmanager

import pytest

from app.knowledge.chunk_models import ChunkNode
from app.knowledge.hierarchical_splitter import HierarchicalSplitter
from app.knowledge.loader import KnowledgeDocument
from app.rag.parent_store import ParentStore
from app.rag.postgres_parent_store import PostgresParentStore


class InMemoryParentStore:
    """Small fake backend used to test the storage contract without PostgreSQL."""

    def __init__(self) -> None:
        self.nodes: dict[str, ChunkNode] = {}

    def upsert(self, nodes):
        if not nodes:
            raise ValueError("nodes 不能为空")
        if any(node.chunk_level not in (1, 2) for node in nodes):
            raise ValueError("FakeParentStore 只接受 L1/L2")
        ids = [node.chunk_id for node in nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("同一批 nodes 中不能包含重复 chunk_id")
        self.nodes.update({node.chunk_id: node for node in nodes})

    def get_many(self, chunk_ids, *, filters=None):
        result = {}
        for chunk_id in dict.fromkeys(chunk_ids):
            node = self.nodes.get(chunk_id)
            if node is None:
                continue
            if filters and any(
                getattr(node, key, node.metadata.get(key)) != value
                for key, value in filters.items()
            ):
                continue
            result[chunk_id] = node
        return result

    def delete_document_version(self, document_version_id, *, filters=None):
        targets = []
        for chunk_id, node in self.nodes.items():
            if node.document_version_id != document_version_id:
                continue
            if filters and any(
                getattr(node, key, node.metadata.get(key)) != value
                for key, value in filters.items()
            ):
                continue
            targets.append(chunk_id)
        for chunk_id in targets:
            self.nodes.pop(chunk_id, None)
        return len(targets)

    def close(self):
        pass


class FakeCursor:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.executed = []
        self.batch = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, statement, params=None):
        self.executed.append((statement, params or []))
        self.rowcount = 1

    def executemany(self, statement, rows):
        self.executed.append((statement, None))
        self.batch.extend(rows)

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def cursor(self):
        return self._cursor


class FakePool:
    def __init__(self, cursor):
        self._connection = FakeConnection(cursor)
        self.closed = False

    @contextmanager
    def connection(self):
        yield self._connection

    def close(self):
        self.closed = True


def _nodes():
    text = "# Intro\n\n" + ("Hierarchical retrieval stores parent context. " * 30)
    return HierarchicalSplitter(
        parent_chunk_size=300,
        leaf_chunk_size=100,
        leaf_chunk_overlap=10,
    ).split_documents(
        [
            KnowledgeDocument(
                content=text,
                metadata={
                    "source": "guide.md",
                    "tenant_id": "tenant-a",
                    "knowledge_base_id": "kb-a",
                    "acl_tags": ["engineering"],
                },
            )
        ]
    )


def test_in_memory_parent_store_implements_protocol_and_scope_filtering():
    nodes = _nodes()
    parents = [node for node in nodes if node.chunk_level in (1, 2)]
    store = InMemoryParentStore()
    assert isinstance(store, ParentStore)

    store.upsert(parents)
    parent = next(node for node in parents if node.chunk_level == 2)
    assert store.get_many([parent.chunk_id]) == {parent.chunk_id: parent}
    assert store.get_many(
        [parent.chunk_id], filters={"tenant_id": "tenant-b"}
    ) == {}
    assert store.delete_document_version(parent.document_version_id) == len(parents)
    assert store.nodes == {}


def test_parent_store_rejects_l3_leaf_nodes():
    pool = FakePool(FakeCursor())
    store = PostgresParentStore("unused", pool=pool, initialize_schema=False)
    leaf = next(node for node in _nodes() if node.chunk_level == 3)
    with pytest.raises(ValueError, match="只接受 L1/L2"):
        store.upsert([leaf])


def test_postgres_upsert_is_parameterized_and_serializes_metadata():
    cursor = FakeCursor()
    store = PostgresParentStore(
        "unused", pool=FakePool(cursor), initialize_schema=False
    )
    parents = [node for node in _nodes() if node.chunk_level in (1, 2)]

    store.upsert(parents)

    statement, _ = cursor.executed[0]
    assert "ON CONFLICT (chunk_id) DO UPDATE" in statement
    assert "metadata" in statement
    assert len(cursor.batch) == len(parents)
    assert cursor.batch[0][0] == parents[0].chunk_id
    assert isinstance(cursor.batch[0][-1], str)


def test_postgres_get_many_applies_safe_scope_filters_and_preserves_order():
    parent = next(node for node in _nodes() if node.chunk_level == 2)
    row = {
        **parent.model_dump(),
        "acl_tags": list(parent.acl_tags),
    }
    cursor = FakeCursor(rows=[row])
    store = PostgresParentStore(
        "unused", pool=FakePool(cursor), initialize_schema=False
    )

    result = store.get_many(
        ["missing", parent.chunk_id],
        filters={"tenant_id": "tenant-a", "knowledge_base_id": "kb-a"},
    )

    assert list(result) == [parent.chunk_id]
    statement, params = cursor.executed[0]
    assert "tenant_id = %s" in statement
    assert "knowledge_base_id = %s" in statement
    assert params == [["missing", parent.chunk_id], "tenant-a", "kb-a"]
    assert result[parent.chunk_id].chunk_level == 2


def test_postgres_filter_rejects_unknown_columns():
    with pytest.raises(ValueError, match="不支持的 ParentStore filter"):
        PostgresParentStore._filter_clause({"content; DROP TABLE": "x"})


def test_postgres_acl_filter_uses_array_overlap():
    sql, params = PostgresParentStore._filter_clause(
        {"acl_tags": ["engineering", "platform"]}
    )
    assert "acl_tags && %s::TEXT[]" in sql
    assert params == [["engineering", "platform"]]
