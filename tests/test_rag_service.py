"""RAGService depends on the generic Retriever contract, not a concrete backend."""

from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTrace,
)
from app.rag.retriever import Retriever
from app.rag.service import RAGService


class StubRetriever:
    def __init__(self):
        self.calls = []

    def retrieve(
        self,
        query,
        *,
        top_k=5,
        filters=None,
        min_score=0.4,
    ):
        self.calls.append((query, top_k, filters, min_score))
        chunk = ChunkRecord.from_document(
            "HNSW is a graph-based ANN index.",
            {"source": "milvus.md"},
        )
        candidate = RetrievalCandidate(
            chunk=chunk,
            rank=1,
            raw_score=0.9,
            score_metric="IP",
            score_direction="higher_is_better",
        )
        trace = RetrievalTrace(
            trace_id="trace-1",
            query=query,
            candidate_count=1,
            returned_count=1,
            filtered_count=0,
            elapsed_ms=1.0,
        )
        return RetrievalResult(candidates=(candidate,), trace=trace)

    def close(self):
        pass


def test_rag_service_accepts_backend_agnostic_retriever():
    adapter = StubRetriever()
    assert isinstance(adapter, Retriever)

    service = RAGService(retriever=adapter)
    result = service.retrieve(
        "what is HNSW?",
        top_k=3,
        min_score=0.2,
        filters={"source": "milvus.md"},
    )

    assert result.candidates[0].chunk.content.startswith("HNSW")
    assert adapter.calls == [
        ("what is HNSW?", 3, {"source": "milvus.md"}, 0.2)
    ]


def test_rag_service_defaults_to_hybrid_factory(monkeypatch):
    import app.rag.service as service_module

    hybrid = StubRetriever()
    monkeypatch.setattr(
        service_module,
        "get_hybrid_retriever",
        lambda: hybrid,
    )

    service = RAGService()
    assert service.retriever is hybrid
