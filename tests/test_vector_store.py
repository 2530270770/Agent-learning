"""Contract tests for the backend-neutral VectorStore adapters."""

import json
import sys
from types import SimpleNamespace

import pytest

from app.rag.vector_store import (
    MilvusVectorStore,
    VectorRecord,
    VectorSearchHit,
    _validate_batch,
)


class FakeMilvusClient:
    def __init__(self):
        self.rows = {}
        self.closed = False

    def has_collection(self, name):
        return True

    def load_collection(self, collection_name):
        self.loaded = collection_name

    def insert(self, collection_name, data):
        for row in data:
            if row["chunk_id"] in self.rows:
                raise ValueError("duplicate primary key")
            self.rows[row["chunk_id"]] = row

    def upsert(self, collection_name, data):
        for row in data:
            self.rows[row["chunk_id"]] = row

    def delete(self, collection_name, filter):
        if filter == 'chunk_id != ""':
            self.rows.clear()
            return
        ids = filter.removeprefix("chunk_id in [").removesuffix("]").split(", ")
        for raw_id in ids:
            self.rows.pop(json.loads(raw_id), None)

    def search(self, **kwargs):
        self.last_search_kwargs = kwargs
        query = kwargs["data"][0]
        ordered = sorted(
            self.rows.values(),
            key=lambda row: sum(a * b for a, b in zip(query, row["embedding"])),
            reverse=True,
        )
        return [[
            {
                "id": row["chunk_id"],
                "distance": sum(
                    a * b for a, b in zip(query, row["embedding"])
                ),
                "entity": {key: value for key, value in row.items() if key != "embedding"},
            }
            for row in ordered[: kwargs["limit"]]
        ]]

    def close(self):
        self.closed = True


def record(record_id="chunk-1", embedding=None, payload=None):
    return VectorRecord(
        id=record_id,
        embedding=embedding if embedding is not None else [1.0, 0.0, 0.0],
        payload=payload if payload is not None else {"content": "example"},
    )


def test_vector_record_rejects_empty_or_non_finite_embeddings():
    with pytest.raises(ValueError, match="不能为空"):
        record(embedding=[])
    with pytest.raises(ValueError, match="有限数值"):
        record(embedding=[1.0, float("nan")])


def test_vector_store_batch_validates_dimension_and_duplicate_ids():
    with pytest.raises(ValueError, match="维度不匹配"):
        _validate_batch([record(embedding=[1.0])], dimension=3)
    with pytest.raises(ValueError, match="重复 id"):
        _validate_batch([record(), record()], dimension=3)


def test_milvus_vector_store_add_search_update_delete_and_close():
    client = FakeMilvusClient()
    store = MilvusVectorStore(
        client=client,
        collection_name="test_chunks",
        dimension=3,
    )
    store.add([record()])
    assert client.loaded == "test_chunks"

    hits = store.search([1.0, 0.0, 0.0], top_k=3)
    assert len(hits) == 1
    assert hits[0].id == "chunk-1"
    assert hits[0].score == 1.0
    assert hits[0].payload["content"] == "example"
    assert hits[0].payload["chunk_id"] == "chunk-1"

    store.update([
        record(
            embedding=[0.0, 1.0, 0.0],
            payload={"content": "updated"},
        )
    ])
    updated = store.search([0.0, 1.0, 0.0], top_k=1)
    assert updated[0].payload["content"] == "updated"

    store.delete(["chunk-1"])
    assert store.search([0.0, 1.0, 0.0], top_k=1) == []
    store.close()
    assert client.closed


def test_milvus_vector_store_rejects_wrong_query_dimension():
    store = MilvusVectorStore(
        client=FakeMilvusClient(),
        dimension=3,
    )
    with pytest.raises(ValueError, match="维度"):
        store.search([1.0, 0.0], top_k=1)


def test_faiss_vector_store_persists_updates_and_deletes(tmp_path):
    pytest.importorskip("faiss")
    from app.rag.vector_store import FaissVectorStore

    store = FaissVectorStore(dimension=3, index_dir=tmp_path)
    store.add([record()])
    first = store.search([1.0, 0.0, 0.0], top_k=1)
    assert first[0].id == "chunk-1"

    store.update([
        record(
            embedding=[0.0, 1.0, 0.0],
            payload={"content": "updated"},
        )
    ])
    store.close()

    reopened = FaissVectorStore(dimension=3, index_dir=tmp_path)
    updated = reopened.search([0.0, 1.0, 0.0], top_k=1)
    assert updated[0].payload == {"content": "updated"}

    reopened.delete(["chunk-1"])
    assert reopened.search([0.0, 1.0, 0.0], top_k=1) == []
    reopened.close()



def test_milvus_vector_store_reset_clears_collection():
    client = FakeMilvusClient()
    store = MilvusVectorStore(
        client=client,
        collection_name="test_chunks",
        dimension=3,
    )
    store.add([record()])
    store.reset()
    assert client.rows == {}



def test_milvus_existing_collection_rejects_embedding_dimension_mismatch():
    client = FakeMilvusClient()
    client.describe_collection = lambda **kwargs: {
        "schema": {
            "fields": [
                {"name": "chunk_id", "type": "VarChar"},
                {"name": "embedding", "type": "FloatVector", "params": {"dim": 4}},
            ]
        }
    }
    with pytest.raises(ValueError, match="向量维度不匹配"):
        MilvusVectorStore(
            client=client,
            collection_name="existing_chunks",
            dimension=3,
        )



def test_milvus_existing_collection_reads_top_level_describe_fields():
    client = FakeMilvusClient()
    client.describe_collection = lambda **kwargs: {
        "collection_name": "existing_chunks",
        "fields": [
            {"name": "chunk_id", "type": "VarChar"},
            {
                "name": "embedding",
                "type": "FloatVector",
                "params": {"dim": 3},
            },
        ],
    }

    store = MilvusVectorStore(
        client=client,
        collection_name="existing_chunks",
        dimension=3,
    )

    assert client.loaded == "existing_chunks"


def test_milvus_existing_collection_rejects_top_level_dimension_mismatch():
    client = FakeMilvusClient()
    client.describe_collection = lambda **kwargs: {
        "fields": [
            {
                "name": "embedding",
                "type": "FloatVector",
                "params": {"dim": 4},
            }
        ]
    }

    with pytest.raises(ValueError, match="向量维度不匹配"):
        MilvusVectorStore(
            client=client,
            collection_name="existing_chunks",
            dimension=3,
        )



def test_milvus_vector_store_pushes_metadata_filters_into_search():
    client = FakeMilvusClient()
    store = MilvusVectorStore(client=client, collection_name="test_chunks", dimension=3)

    store.search(
        [1.0, 0.0, 0.0],
        top_k=3,
        filters={"source": "kubernetes", "document_id": ["doc-1", "doc-2"], "team": "infra"},
    )

    assert client.last_search_kwargs["limit"] == 3
    assert client.last_search_kwargs["search_params"] == {
        "metric_type": "IP",
        "params": {},
    }
    assert client.last_search_kwargs["filter"] == (
        'source == "kubernetes" and document_id in ["doc-1", "doc-2"] '
        'and metadata["team"] == "infra"'
    )


def test_milvus_filter_expression_rejects_unsafe_keys_and_values():
    from app.rag.vector_store import _build_milvus_filter_expr

    with pytest.raises(ValueError, match="字段名"):
        _build_milvus_filter_expr({"source || true": "kubernetes"})
    with pytest.raises(ValueError, match="仅支持"):
        _build_milvus_filter_expr({"page": {"gte": 2}})
    with pytest.raises(ValueError, match="不能为空"):
        _build_milvus_filter_expr({"source": []})



def test_faiss_vector_store_filters_metadata_before_top_k(tmp_path):
    pytest.importorskip("faiss")
    from app.rag.vector_store import FaissVectorStore

    store = FaissVectorStore(dimension=3, index_dir=tmp_path)
    store.add([
        record(
            "python",
            embedding=[1.0, 0.0, 0.0],
            payload={"content": "Python", "source": "python.md"},
        ),
        record(
            "kubernetes",
            embedding=[0.8, 0.6, 0.0],
            payload={"content": "Kubernetes", "source": "kubernetes.md"},
        ),
    ])

    hits = store.search(
        [1.0, 0.0, 0.0],
        top_k=1,
        filters={"source": "kubernetes.md"},
    )

    assert len(hits) == 1
    assert hits[0].id == "kubernetes"
    store.close()



@pytest.mark.parametrize(
    ("index_type", "build_params", "search_params", "expected"),
    [
        ("IVF_FLAT", {"nlist": 128}, {"nprobe": 16}, {"nprobe": 16}),
        ("HNSW", {"M": 16, "efConstruction": 200}, {"ef": 64}, {"ef": 64}),
    ],
)
def test_milvus_vector_store_uses_configured_ann_search_params(
    index_type, build_params, search_params, expected
):
    client = FakeMilvusClient()
    store = MilvusVectorStore(
        client=client,
        dimension=3,
        index_type=index_type,
        index_build_params=build_params,
        search_params=search_params,
    )

    store.search([1.0, 0.0, 0.0], top_k=10)

    assert client.last_search_kwargs["search_params"] == {
        "metric_type": "IP",
        "params": expected,
    }
    if index_type == "HNSW":
        assert client.last_search_kwargs["search_params"]["params"]["ef"] >= 10


def test_milvus_vector_store_rejects_invalid_ivf_search_params():
    with pytest.raises(ValueError, match="nprobe"):
        MilvusVectorStore(
            client=FakeMilvusClient(),
            dimension=3,
            index_type="IVF_FLAT",
            index_build_params={"nlist": 16},
            search_params={"nprobe": 32},
        )


def test_milvus_vector_store_rejects_unsupported_index_type():
    with pytest.raises(ValueError, match="index_type"):
        MilvusVectorStore(
            client=FakeMilvusClient(),
            dimension=3,
            index_type="IVF_PQ",
        )



def test_milvus_collection_creation_uses_configured_index_build_params(monkeypatch):
    class FakeSchema:
        def add_field(self, **kwargs):
            pass

    class FakeIndexParams:
        def __init__(self):
            self.indexes = []

        def add_index(self, **kwargs):
            self.indexes.append(kwargs)

    class NewCollectionClient(FakeMilvusClient):
        def has_collection(self, name):
            return False

        def create_schema(self, **kwargs):
            return FakeSchema()

        def prepare_index_params(self):
            self.index_params = FakeIndexParams()
            return self.index_params

        def create_collection(self, **kwargs):
            self.created_collection = kwargs

    monkeypatch.setitem(
        sys.modules,
        "pymilvus",
        SimpleNamespace(
            DataType=SimpleNamespace(
                VARCHAR="VARCHAR",
                INT64="INT64",
                JSON="JSON",
                FLOAT_VECTOR="FLOAT_VECTOR",
            )
        ),
    )
    client = NewCollectionClient()
    MilvusVectorStore(
        client=client,
        dimension=3,
        index_type="HNSW",
        index_build_params={"M": 24, "efConstruction": 300},
        search_params={"ef": 80},
    )

    assert client.index_params.indexes == [
        {
            "field_name": "embedding",
            "index_type": "HNSW",
            "metric_type": "IP",
            "params": {"M": 24, "efConstruction": 300},
        }
    ]
    assert client.created_collection["collection_name"] == "knowledge_chunks"
