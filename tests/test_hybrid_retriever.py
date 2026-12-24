"""Tests for dense + BM25 fusion and RRF ranking."""

import threading

import pytest

from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTrace,
)
from app.rag.hybrid_retriever import HybridRetriever


def make_result(query, rows, mode):
    candidates = tuple(
        RetrievalCandidate(
            chunk=ChunkRecord.from_document(
                f"content for {chunk_id}",
                {
                    "chunk_id": chunk_id,
                    "document_id": "doc",
                    "document_version_id": "v1",
                    "source": "guide.md",
                    "chunk_index": index,
                },
            ),
            retriever=mode,
            rank=index,
            raw_score=score,
            score_metric="IP" if mode == "dense" else "BM25",
            score_direction="higher_is_better",
            dense_rank=index if mode == "dense" else None,
            sparse_rank=index if mode == "sparse" else None,
        )
        for index, (chunk_id, score) in enumerate(rows, start=1)
    )
    return RetrievalResult(
        candidates=candidates,
        trace=RetrievalTrace(
            trace_id=f"{mode}-trace",
            query=query,
            retrieval_mode=mode,
            candidate_count=len(candidates),
            returned_count=len(candidates),
            filtered_count=0,
            elapsed_ms=1,
        ),
    )


class StubRetriever:
    def __init__(self, result):
        self.result = result
        self.calls = []
        self.closed = False

    def retrieve(self, query, *, top_k=5, filters=None, min_score=None):
        self.calls.append((query, top_k, filters, min_score))
        return self.result

    def close(self):
        self.closed = True


def build_hybrid(dense_rows, sparse_rows, *, rrf_k=60):
    dense = StubRetriever(make_result("pod", dense_rows, "dense"))
    sparse = StubRetriever(make_result("pod", sparse_rows, "sparse"))
    return HybridRetriever(dense, sparse, rrf_k=rrf_k), dense, sparse


def test_rrf_rewards_candidates_found_by_both_branches_and_preserves_ranks():
    hybrid, dense, sparse = build_hybrid(
        [("shared", 0.9), ("dense-only", 0.8)],
        [("sparse-only", 8.0), ("shared", 4.0)],
    )
    result = hybrid.retrieve("pod", top_k=3, min_score=0.4)

    assert [item.chunk.chunk_id for item in result.candidates] == [
        "shared",
        "sparse-only",
        "dense-only",
    ]
    shared = result.candidates[0]
    assert shared.retriever == "hybrid"
    assert shared.dense_rank == 1
    assert shared.sparse_rank == 2
    assert shared.rrf_score == pytest.approx(1 / 61 + 1 / 62)
    assert result.trace.retrieval_mode == "hybrid"
    assert result.trace.parameters["fusion"] == "reciprocal_rank_fusion"
    assert dense.calls == [("pod", 6, None, 0.4)]
    # A dense cutoff must never be reused as a BM25 cutoff.
    assert sparse.calls == [("pod", 6, None, None)]


def test_top_k_clips_fused_union_and_records_trace_reason():
    hybrid, _, _ = build_hybrid(
        [("a", 0.9), ("b", 0.8)],
        [("c", 5.0), ("d", 4.0)],
    )
    result = hybrid.retrieve("pod", top_k=2)

    assert len(result.candidates) == 2
    assert result.trace.candidate_count == 4
    assert result.trace.returned_count == 2
    assert result.trace.filtered_count == 2
    assert result.trace.filter_reasons == {"beyond_top_k": 2}
    assert [x.filter_reason for x in result.trace.candidates] == [
        None, None, "beyond_top_k", "beyond_top_k"
    ]


def test_filters_are_passed_to_both_legs_and_empty_results_are_valid():
    hybrid, dense, sparse = build_hybrid([], [])
    result = hybrid.retrieve("pod", top_k=4, filters={"source": "guide.md"})

    assert result.candidates == ()
    assert result.trace.candidate_count == 0
    assert dense.calls == [("pod", 8, {"source": "guide.md"}, 0.4)]
    assert sparse.calls == [("pod", 8, {"source": "guide.md"}, None)]


def test_validation_and_close_lifecycle():
    hybrid, dense, sparse = build_hybrid([], [])
    with pytest.raises(ValueError, match="query"):
        hybrid.retrieve(" ")
    with pytest.raises(ValueError, match="top_k"):
        hybrid.retrieve("pod", top_k=0)
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(dense, sparse, rrf_k=0)
    hybrid.close()
    assert dense.closed and sparse.closed


def test_duplicate_chunk_ids_keep_best_rank_per_branch():
    hybrid, _, _ = build_hybrid(
        [("same", 0.9), ("same", 0.8)],
        [("same", 4.0), ("other", 3.0)],
    )

    result = hybrid.retrieve("pod", top_k=3)

    shared = next(item for item in result.candidates if item.chunk.chunk_id == "same")
    assert shared.dense_rank == 1
    assert shared.sparse_rank == 1
    assert shared.rrf_score == pytest.approx(2 / 61)
    assert len([item for item in result.candidates if item.chunk.chunk_id == "same"]) == 1

def test_dense_and_sparse_retrieval_run_concurrently():
    barrier = threading.Barrier(2)
    thread_ids = []

    class ConcurrentStubRetriever(StubRetriever):
        def retrieve(self, query, *, top_k=5, filters=None, min_score=None):
            self.calls.append((query, top_k, filters, min_score))
            thread_ids.append(threading.get_ident())
            barrier.wait(timeout=2)
            return self.result

    dense = ConcurrentStubRetriever(make_result("pod", [("dense", 0.9)], "dense"))
    sparse = ConcurrentStubRetriever(make_result("pod", [("sparse", 5.0)], "sparse"))
    hybrid = HybridRetriever(dense, sparse)

    result = hybrid.retrieve("pod", top_k=2)

    assert {item.chunk.chunk_id for item in result.candidates} == {"dense", "sparse"}
    assert len(thread_ids) == 2
    assert len(set(thread_ids)) == 2




def test_candidate_multiplier_one_limits_each_branch_to_final_top_k():
    dense = StubRetriever(make_result("pod", [("d1", 0.9), ("d2", 0.8)], "dense"))
    sparse = StubRetriever(make_result("pod", [("s1", 5.0), ("s2", 4.0)], "sparse"))
    hybrid = HybridRetriever(dense, sparse, candidate_multiplier=1)

    result = hybrid.retrieve("pod", top_k=2)

    assert dense.calls == [("pod", 2, None, 0.4)]
    assert sparse.calls == [("pod", 2, None, None)]
    assert result.trace.parameters["candidate_multiplier"] == 1
    assert result.trace.parameters["candidate_k"] == 2
