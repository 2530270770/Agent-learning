"""RAGService depends on the generic Retriever contract, not a concrete backend."""

from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTrace,
)
from app.rag.interfaces import Retriever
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


def test_rag_service_defaults_to_reranked_hybrid_factory(monkeypatch):
    import app.rag.service as service_module

    hybrid = StubRetriever()
    monkeypatch.setattr(
        service_module,
        "get_reranked_hybrid_retriever",
        lambda: hybrid,
    )

    service = RAGService()
    assert service.retriever is hybrid


def test_hybrid_rrf_score_is_rendered_in_agent_context(monkeypatch):
    chunk = ChunkRecord.from_document(
        "BM25 and dense retrieval are fused by RRF.",
        {"source": "retrieval.md"},
    )
    rrf_score = 1 / 61 + 1 / 62
    candidate = RetrievalCandidate(
        chunk=chunk,
        retriever="hybrid",
        rank=1,
        dense_rank=1,
        sparse_rank=2,
        rrf_score=rrf_score,
    )
    trace = RetrievalTrace(
        trace_id="hybrid-trace",
        query="RRF",
        retrieval_mode="hybrid",
        candidate_count=1,
        returned_count=1,
        filtered_count=0,
        elapsed_ms=1.0,
    )
    result = RetrievalResult(candidates=(candidate,), trace=trace)

    class ResultRetriever:
        def retrieve(self, *args, **kwargs):
            return result

        def close(self):
            pass

    monkeypatch.setattr(
        "app.rag.service.limit_context_by_tokens",
        lambda rows, max_tokens: rows,
    )
    context = RAGService(retriever=ResultRetriever()).retrieve_context("RRF")

    assert "RRF 融合分数：" in context
    assert str(rrf_score) in context
    assert "相关度分数：None" not in context


def test_reranker_score_and_original_rrf_score_are_both_rendered(monkeypatch):
    chunk = ChunkRecord.from_document(
        "Cross Encoder jointly scores query and document.",
        {"source": "reranker.md"},
    )
    candidate = RetrievalCandidate(
        chunk=chunk,
        retriever="hybrid",
        rank=1,
        retrieval_rank=3,
        dense_rank=2,
        sparse_rank=4,
        rrf_score=0.031,
        rerank_score=0.92,
    )
    trace = RetrievalTrace(
        trace_id="reranked",
        query="reranker",
        retrieval_mode="hybrid+rerank",
        candidate_count=3,
        returned_count=1,
        filtered_count=2,
        elapsed_ms=2.0,
    )

    class ResultRetriever:
        def retrieve(self, *args, **kwargs):
            return RetrievalResult(candidates=(candidate,), trace=trace)

        def close(self):
            pass

    monkeypatch.setattr(
        "app.rag.service.limit_context_by_tokens",
        lambda rows, max_tokens: rows,
    )
    context = RAGService(retriever=ResultRetriever()).retrieve_context("reranker")

    assert "Reranker 相关性分数：0.92" in context
    assert "RRF 融合分数：0.031" in context
    assert "精排前排名：3" in context
