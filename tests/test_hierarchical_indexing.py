from __future__ import annotations

import numpy as np
import pytest

from app.knowledge.chunk_models import ChunkNode
from app.knowledge.loader import KnowledgeDocument
from app.rag import hierarchical_indexing as indexing


class FakeEmbedding:
    def __init__(self):
        self.batch_sizes = []

    def encode_documents(self, texts, *, batch_size=32):
        self.batch_sizes.append((len(texts), batch_size))
        return np.ones((len(texts), 4), dtype=np.float32)


class FakeParentStore:
    def __init__(self):
        self.nodes = []
        self.closed = False

    def upsert(self, nodes):
        self.nodes.extend(nodes)

    def get_many(self, chunk_ids, *, filters=None):
        return {}

    def delete_document_version(self, document_version_id, *, filters=None):
        return 0

    def close(self):
        self.closed = True


class FakeVectorStore:
    metric_type = "IP"
    score_direction = "higher_is_better"

    def __init__(self):
        self.records = []
        self.closed = False
        self.flush_count = 0
        self.update_batch_sizes = []

    def reset(self):
        pass

    def add(self, records):
        self.records.extend(records)

    def update(self, records):
        self.update_batch_sizes.append(len(records))
        self.records.extend(records)

    def delete(self, ids):
        pass

    def search(self, query_vector, *, top_k=5, filters=None):
        return []

    def close(self):
        self.closed = True

    def flush(self):
        self.flush_count += 1


def test_build_hierarchical_index_writes_parents_and_leaf_vectors(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        indexing,
        "iter_documents",
        lambda _: iter([
            KnowledgeDocument(
                content="# Retrieval\n\n" + "Parent and child chunks. " * 80,
                metadata={"source": "guide.md"},
            )
        ]),
    )
    parent_store = FakeParentStore()
    dense_store = FakeVectorStore()
    monkeypatch.setattr(indexing, "create_parent_store", lambda: parent_store)
    monkeypatch.setattr(indexing, "create_vector_store", lambda **_: dense_store)

    embedding = FakeEmbedding()
    result = indexing.build_hierarchical_knowledge_base(
        "unused",
        parent_chunk_size=300,
        leaf_chunk_size=100,
        leaf_chunk_overlap=10,
        batch_size=2,
        embedding_model=embedding,
        build_bm25=False,
    )

    assert result["l1_count"] == 1
    assert result["l2_count"] > 0
    assert result["l3_count"] == len(dense_store.records)
    assert len(parent_store.nodes) == result["l1_count"] + result["l2_count"]
    assert all(node.chunk_level in (1, 2) for node in parent_store.nodes)
    assert all(record.payload["chunk_level"] == 3 for record in dense_store.records)
    assert dense_store.flush_count == 1
    assert max(dense_store.update_batch_sizes) <= 2
    assert max(size for size, _ in embedding.batch_sizes) <= 2
    assert all(model_batch == 2 for _, model_batch in embedding.batch_sizes)
    assert (tmp_path / result["manifest_path"]).exists()
    assert parent_store.closed
    assert dense_store.closed


def test_build_hierarchical_index_can_populate_bm25_collection(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        indexing,
        "iter_documents",
        lambda _: iter([
            KnowledgeDocument(
                content="Dense and sparse retrieval. " * 80,
                metadata={"source": "guide.txt"},
            )
        ]),
    )
    parent_store = FakeParentStore()
    dense_store = FakeVectorStore()
    sparse_store = FakeVectorStore()
    monkeypatch.setattr(indexing, "create_parent_store", lambda: parent_store)
    created = iter([dense_store, sparse_store])
    monkeypatch.setattr(indexing, "create_vector_store", lambda **_: next(created))
    monkeypatch.setattr(
        indexing.settings, "milvus_hierarchical_collection_name", "dense_test"
    )
    monkeypatch.setattr(
        indexing.settings,
        "milvus_hierarchical_sparse_collection_name",
        "sparse_test",
    )

    result = indexing.build_hierarchical_knowledge_base(
        "unused",
        parent_chunk_size=300,
        leaf_chunk_size=100,
        leaf_chunk_overlap=10,
        embedding_model=FakeEmbedding(),
        build_bm25=True,
    )

    assert result["bm25_enabled"] is True
    assert len(dense_store.records) == len(sparse_store.records) == result["l3_count"]
    assert dense_store.update_batch_sizes == sparse_store.update_batch_sizes
    assert [r.id for r in dense_store.records] == [r.id for r in sparse_store.records]
    assert dense_store.closed and sparse_store.closed and parent_store.closed


def test_hierarchy_validator_rejects_missing_parent():
    root = ChunkNode(
        chunk_id="root",
        document_id="doc",
        document_version_id="version",
        content="root",
        source="x.txt",
        chunk_level=1,
        chunk_index=0,
        content_hash="root-hash",
        chunker_version="v1",
        root_chunk_id="root",
    )
    leaf = ChunkNode(
        chunk_id="leaf",
        document_id="doc",
        document_version_id="version",
        content="leaf",
        source="x.txt",
        chunk_level=3,
        chunk_index=0,
        content_hash="hash",
        chunker_version="v1",
        parent_chunk_id="missing",
        root_chunk_id="root",
    )
    with pytest.raises(ValueError, match="缺少合法的 L2 Parent"):
        indexing._validate_hierarchy([root, leaf])
