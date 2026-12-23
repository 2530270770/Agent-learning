"""Opt-in integration test against a real Milvus Standalone service."""

import os
import uuid

import pytest

from app.rag.vector_store import MilvusVectorStore, VectorRecord


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MILVUS_INTEGRATION") != "1",
    reason="set RUN_MILVUS_INTEGRATION=1 to run against a real Milvus service",
)


def test_real_milvus_collection_insert_search_update_delete():
    from app.config import settings

    collection = f"milvus_it_{uuid.uuid4().hex[:10]}"
    store = MilvusVectorStore(
        uri=settings.milvus_uri,
        collection_name=collection,
        dimension=3,
        metric_type="IP",
    )
    try:
        store.add(
            [
                VectorRecord(
                    id="it-x",
                    embedding=[1.0, 0.0, 0.0],
                    payload={
                        "content": "x axis",
                        "source": "integration",
                        "team": "platform",
                    },
                ),
                VectorRecord(
                    id="it-y",
                    embedding=[0.0, 1.0, 0.0],
                    payload={
                        "content": "y axis",
                        "source": "integration",
                        "team": "platform",
                    },
                ),
                VectorRecord(
                    id="it-z",
                    embedding=[0.0, 1.1, 0.0],
                    payload={
                        "content": "z axis from another team",
                        "source": "integration",
                        "team": "infra",
                    },
                ),
            ]
        )
        store.flush()
        hits = store.search([1.0, 0.0, 0.0], top_k=2)
        assert hits[0].id == "it-x"
        assert hits[0].payload["content"] == "x axis"

        # JSON metadata and scalar-column filters run inside Milvus before Top-K.
        filtered = store.search(
            [0.0, 1.0, 0.0],
            top_k=1,
            filters={"source": "integration", "team": "platform"},
        )
        assert len(filtered) == 1
        assert filtered[0].id == "it-y"

        store.update(
            [
                VectorRecord(
                    id="it-x",
                    embedding=[0.0, 0.0, 1.0],
                    payload={"content": "updated z axis", "source": "integration"},
                )
            ]
        )
        store.flush()
        updated = store.search([0.0, 0.0, 1.0], top_k=1)
        assert updated[0].id == "it-x"
        assert updated[0].payload["content"] == "updated z axis"

        store.delete(["it-x", "it-y", "it-z"])
        store.flush()
        assert store.search([1.0, 0.0, 0.0], top_k=2) == []
    finally:
        try:
            store.client.drop_collection(collection_name=collection)
        finally:
            store.close()


def test_real_milvus_bm25_collection_insert_and_search():
    """Verify BM25 Function, analyzer, sparse index, and raw-text search."""
    from app.config import settings

    collection = f"milvus_bm25_it_{uuid.uuid4().hex[:10]}"
    store = MilvusVectorStore(
        uri=settings.milvus_uri,
        collection_name=collection,
        dimension=3,
        enable_bm25=True,
        bm25_k1=1.2,
        bm25_b=0.75,
    )
    try:
        store.add(
            [
                VectorRecord(
                    id="bm25-pod",
                    embedding=[1.0, 0.0, 0.0],
                    payload={
                        "content": "Kubernetes Pod 是 Kubernetes 中最小的部署和调度单元。",
                        "source": "pods.md",
                    },
                ),
                VectorRecord(
                    id="bm25-service",
                    embedding=[0.0, 1.0, 0.0],
                    payload={
                        "content": "Kubernetes Service 为一组 Pod 提供稳定的网络访问入口。",
                        "source": "services.md",
                    },
                ),
                VectorRecord(
                    id="bm25-milvus",
                    embedding=[0.0, 0.0, 1.0],
                    payload={
                        "content": "Milvus 使用 Collection 存储向量和标量字段。",
                        "source": "milvus.md",
                    },
                ),
            ]
        )
        store.flush()

        hits = store.search_sparse("Kubernetes Pod", top_k=2)
        assert hits
        assert hits[0].id == "bm25-pod"
        assert hits[0].score_metric == "BM25"
        assert hits[0].score > 0

        filtered = store.search_sparse(
            "Kubernetes", top_k=3, filters={"source": "services.md"}
        )
        assert filtered
        assert all(hit.payload["source"] == "services.md" for hit in filtered)
    finally:
        try:
            store.client.drop_collection(collection_name=collection)
        finally:
            store.close()
