"""Unit tests for standalone BM25 Sparse Retriever."""
from app.rag.sparse_retriever import MilvusSparseRetriever
from app.rag.vector_store import VectorSearchHit

class FakeStore:
    def __init__(self, hits):
        self.hits, self.last, self.closed = hits, None, False
    def search_sparse(self, query_text, *, top_k=5, filters=None):
        self.last = (query_text, top_k, filters)
        return self.hits[:top_k]
    def close(self):
        self.closed = True

def make_hit(cid, score, text):
    return VectorSearchHit(
        id=cid, score=score,
        payload={"chunk_id": cid, "document_id": "d1",
                 "document_version_id": "v1", "content": text,
                 "source": "guide.md", "chunk_index": 0},
        score_metric="BM25", score_direction="higher_is_better",
    )

def test_sparse_retriever_maps_hits_and_trace():
    store = FakeStore([make_hit("c1", 4.2, "BM25 Function"), make_hit("c2", 2.0, "Sparse")])
    result = MilvusSparseRetriever(store).retrieve("BM25 Function", top_k=2, filters={"source":"guide.md"})
    assert store.last == ("BM25 Function", 2, {"source":"guide.md"})
    assert [x.chunk.chunk_id for x in result.candidates] == ["c1", "c2"]
    assert result.candidates[0].retriever == "sparse"
    assert result.candidates[0].sparse_rank == 1
    assert result.candidates[0].score_metric == "BM25"
    assert result.trace.retrieval_mode == "sparse"

def test_sparse_retriever_threshold_is_optional():
    store = FakeStore([make_hit("c1", 4.2, "good"), make_hit("c2", 0.2, "weak")])
    result = MilvusSparseRetriever(store).retrieve("good", top_k=2, min_score=1.0)
    assert [x.chunk.chunk_id for x in result.candidates] == ["c1"]
    assert result.trace.filter_reasons == {"below_min_score": 1}

def test_sparse_retriever_validation_and_close():
    import pytest
    store = FakeStore([])
    retriever = MilvusSparseRetriever(store)
    with pytest.raises(ValueError, match="query"):
        retriever.retrieve(" ")
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("query", top_k=0)
    retriever.close()
    assert store.closed
