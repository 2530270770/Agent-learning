"""Unit tests for MilvusDenseRetriever without requiring a running Milvus server."""

import json

import pytest

from app.rag.milvus_retriever import (
    MilvusDenseRetriever,
    build_filter_expression,
)


class FakeEmbeddingModel:
    def encode_query(self, query):
        assert query == "what is HNSW?"
        return [[0.1, 0.2, 0.3]]


class FakeMilvusClient:
    def __init__(self, hits=None, error=None):
        self.hits = hits or []
        self.error = error
        self.loaded = []
        self.calls = []
        self.closed = False

    def load_collection(self, collection_name):
        self.loaded.append(collection_name)

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return [self.hits]

    def close(self):
        self.closed = True


def make_hit(chunk_id, distance, content):
    return {
        "id": chunk_id,
        "distance": distance,
        "entity": {
            "chunk_id": chunk_id,
            "document_id": "doc_1",
            "document_version_id": "ver_1",
            "content": content,
            "source": "milvus.pdf",
            "chunk_index": 0,
            "page": 10,
            "section_path": "HNSW",
            "chunk_level": 1,
            "content_hash": "hash",
            "metadata": {"category": "database"},
        },
    }


def test_milvus_adapter_maps_hits_to_retrieval_candidates():
    client = FakeMilvusClient([
        make_hit("chunk_1", 0.91, "HNSW is a graph index"),
        make_hit("chunk_2", 0.25, "Other content"),
    ])
    retriever = MilvusDenseRetriever(
        client=client,
        embedding_model=FakeEmbeddingModel(),
        metric_type="IP",
    )
    result = retriever.retrieve("what is HNSW?", top_k=2, min_score=0.4)

    assert client.loaded == ["knowledge_chunks"]
    assert [item.chunk.chunk_id for item in result.candidates] == ["chunk_1"]
    candidate = result.candidates[0]
    assert candidate.raw_score == 0.91
    assert candidate.score_metric == "IP"
    assert candidate.score_direction == "higher_is_better"
    assert candidate.chunk.content == "HNSW is a graph index"
    assert candidate.chunk.metadata["category"] == "database"
    assert result.trace.filter_reasons == {"below_min_score": 1}
    assert client.calls[0]["anns_field"] == "embedding"
    assert client.calls[0]["search_params"]["metric_type"] == "IP"
    assert client.calls[0]["output_fields"]


def test_l2_uses_lower_is_better_threshold_direction():
    client = FakeMilvusClient([
        make_hit("chunk_1", 0.2, "near"),
        make_hit("chunk_2", 0.8, "far"),
    ])
    retriever = MilvusDenseRetriever(
        client=client,
        embedding_model=FakeEmbeddingModel(),
        metric_type="L2",
    )
    result = retriever.retrieve("what is HNSW?", top_k=2, min_score=0.5)
    assert [item.chunk.content for item in result.candidates] == ["near"]
    assert result.candidates[0].score_direction == "lower_is_better"


def test_filter_expression_escapes_values_and_rejects_unknown_fields():
    escaped_source = json.dumps('a"b.pdf', ensure_ascii=False)
    expression = build_filter_expression({"source": 'a"b.pdf', "page": 3})
    assert expression == f"source == {escaped_source} and page == 3"
    assert build_filter_expression({"source": ["a.pdf", "b.pdf"]}) == (
        'source in ["a.pdf", "b.pdf"]'
    )
    with pytest.raises(ValueError, match="不支持"):
        build_filter_expression({"arbitrary_expression": "x"})
    with pytest.raises(ValueError, match="不支持"):
        build_filter_expression({"source": object()})


def test_milvus_adapter_propagates_search_failure_as_domain_error():
    client = FakeMilvusClient(error=TimeoutError("timed out"))
    retriever = MilvusDenseRetriever(
        client=client,
        embedding_model=FakeEmbeddingModel(),
        load_collection=False,
    )
    from app.rag.exceptions import VectorSearchError

    with pytest.raises(VectorSearchError):
        retriever.retrieve("what is HNSW?")


def test_milvus_adapter_close_releases_client():
    client = FakeMilvusClient()
    retriever = MilvusDenseRetriever(
        client=client,
        embedding_model=FakeEmbeddingModel(),
        load_collection=False,
    )
    retriever.close()
    assert client.closed
