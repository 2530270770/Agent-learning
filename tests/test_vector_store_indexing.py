"""End-to-end unit tests for the VectorStore indexing and retrieval path."""

import numpy as np
from langchain_core.documents import Document

from app.rag import indexing
from app.rag.vector_store_retriever import VectorStoreDenseRetriever


class FakeEmbeddingModel:
    def encode_documents(self, texts):
        return np.asarray(
            [[1.0, 0.0] if "first" in text else [0.0, 1.0] for text in texts],
            dtype=np.float32,
        )

    def encode_query(self, query):
        return np.asarray([[1.0, 0.0]], dtype=np.float32)


class FakeVectorStore:
    metric_type = "IP"
    score_direction = "higher_is_better"

    def __init__(self):
        self.records = {}
        self.reset_called = False
        self.closed = False
        self.last_search = None

    def reset(self):
        self.records.clear()
        self.reset_called = True

    def add(self, records):
        for record in records:
            self.records[record.id] = record

    def update(self, records):
        self.add(records)

    def delete(self, ids):
        for record_id in ids:
            self.records.pop(record_id, None)

    def search(self, query_vector, *, top_k=5, filters=None):
        self.last_search = {"top_k": top_k, "filters": filters}
        eligible = [
            record for record in self.records.values()
            if not filters or all(
                record.payload.get(key) in value
                if isinstance(value, (list, tuple, set))
                else record.payload.get(key) == value
                for key, value in filters.items()
            )
        ]
        ranked = sorted(
            eligible,
            key=lambda record: sum(
                a * b for a, b in zip(query_vector, record.embedding)
            ),
            reverse=True,
        )
        from app.rag.vector_store import VectorSearchHit

        return [
            VectorSearchHit(
                id=record.id,
                score=sum(
                    a * b for a, b in zip(query_vector, record.embedding)
                ),
                payload=record.payload,
            )
            for record in ranked[:top_k]
        ]

    def close(self):
        self.closed = True


def test_build_knowledge_base_embeds_chunks_and_writes_vector_records(monkeypatch):
    documents = [
        Document(
            page_content="first chunk",
            metadata={
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "document_version_id": "ver-1",
                "source": "guide.md",
                "chunk_index": 0,
                "content_hash": "hash-1",
                "chunk_level": 1,
            },
        ),
        Document(
            page_content="second chunk",
            metadata={
                "chunk_id": "chunk-2",
                "document_id": "doc-1",
                "document_version_id": "ver-1",
                "source": "guide.md",
                "chunk_index": 1,
                "content_hash": "hash-2",
                "chunk_level": 1,
            },
        ),
    ]
    store = FakeVectorStore()
    monkeypatch.setattr(indexing, "load_and_split", lambda *args, **kwargs: documents)
    monkeypatch.setattr(indexing, "create_vector_store", lambda **kwargs: store)

    result = indexing.build_knowledge_base(
        "unused",
        batch_size=1,
        embedding_model=FakeEmbeddingModel(),
    )

    assert result["chunk_count"] == 2
    assert result["inserted_count"] == 2
    assert store.reset_called
    assert store.closed
    assert store.records["chunk-1"].embedding == [1.0, 0.0]
    assert store.records["chunk-2"].payload["content"] == "second chunk"


def test_vector_store_dense_retriever_maps_hits_to_rag_contracts():
    store = FakeVectorStore()
    from app.rag.vector_store import VectorRecord

    store.add(
        [
            VectorRecord(
                id="chunk-1",
                embedding=[1.0, 0.0],
                payload={
                    "chunk_id": "chunk-1",
                    "content": "first chunk",
                    "source": "guide.md",
                    "document_id": "doc-1",
                    "document_version_id": "ver-1",
                    "chunk_index": 0,
                    "content_hash": "hash-1",
                },
            )
        ]
    )
    retriever = VectorStoreDenseRetriever(store, embedding_model=FakeEmbeddingModel())
    result = retriever.retrieve("query", min_score=0.5)

    assert len(result.candidates) == 1
    assert result.candidates[0].chunk.content == "first chunk"
    assert result.candidates[0].chunk.chunk_id == "chunk-1"
    assert result.candidates[0].score_metric == "IP"
    assert result.trace.returned_count == 1



def test_retriever_passes_filters_to_vector_store_without_oversampling():
    store = FakeVectorStore()
    from app.rag.vector_store import VectorRecord

    store.add([
        VectorRecord(
            id="chunk-k8s",
            embedding=[1.0, 0.0],
            payload={
                "chunk_id": "chunk-k8s",
                "content": "Kubernetes Pod",
                "source": "kubernetes.md",
                "document_id": "doc-k8s",
                "document_version_id": "ver-1",
                "chunk_index": 0,
                "content_hash": "hash-k8s",
            },
        )
    ])
    retriever = VectorStoreDenseRetriever(store, embedding_model=FakeEmbeddingModel())

    result = retriever.retrieve(
        "pod",
        top_k=2,
        filters={"source": "kubernetes.md"},
        min_score=None,
    )

    assert len(result.candidates) == 1
    assert store.last_search == {
        "top_k": 2,
        "filters": {"source": "kubernetes.md"},
    }
