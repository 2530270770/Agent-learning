"""Hybrid retrieval using Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from app.rag.contracts import (
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTraceCandidate,
)
from app.rag.dense_retriever import DenseRetriever
from app.rag.sparse_retriever import MilvusSparseRetriever
from app.rag.tracing import build_retrieval_trace


class HybridRetriever:
    """Fuse dense semantic and sparse BM25 rankings without mixing raw scores.

    Each branch retrieves a wider candidate pool (2 * final top_k by default).
    RRF contributes 1 / (rrf_k + rank) for each branch in which a chunk appears.
    Dense min_score is applied only to the dense branch; BM25 has its own score
    scale and therefore receives no dense threshold.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: MilvusSparseRetriever,
        *,
        rrf_k: int = 60,
        candidate_multiplier: int = 2,
    ) -> None:
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ValueError("rrf_k 必须是正整数")
        if (
            isinstance(candidate_multiplier, bool)
            or not isinstance(candidate_multiplier, int)
            or candidate_multiplier < 1
        ):
            raise ValueError("candidate_multiplier 必须是大于等于 1 的整数")
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict | None = None,
        min_score: float | None = 0.40,
    ) -> RetrievalResult:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空，且必须是字符串")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k 必须是正整数")
        if min_score is not None:
            try:
                dense_threshold = float(min_score)
            except (TypeError, ValueError) as exc:
                raise ValueError("min_score 必须是有限数值") from exc
            if not math.isfinite(dense_threshold):
                raise ValueError("min_score 必须是有限数值")
        else:
            dense_threshold = None

        started = perf_counter()
        candidate_k = max(top_k, top_k * self.candidate_multiplier)

        # Run the independent retrieval legs concurrently. Keep score semantics
        # local to each retriever: the dense threshold must never be passed to BM25.
        with ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="hybrid-retrieval",
        ) as executor:
            dense_future = executor.submit(
                self.dense_retriever.retrieve,
                query,
                top_k=candidate_k,
                filters=filters,
                min_score=dense_threshold,
            )
            sparse_future = executor.submit(
                self.sparse_retriever.retrieve,
                query,
                top_k=candidate_k,
                filters=filters,
                min_score=None,
            )
            # Both tasks have already been submitted, so waiting for either
            # result does not serialize the actual retrieval work.
            dense_result = dense_future.result()
            sparse_result = sparse_future.result()

        # A chunk may be found by either or both branches. Store its source
        # record once and retain each branch's independent rank.
        fused: dict[str, dict] = {}

        for candidate in dense_result.candidates:
            chunk_id = candidate.chunk.chunk_id
            entry = fused.setdefault(
                chunk_id,
                {"chunk": candidate.chunk, "dense_rank": None, "sparse_rank": None},
            )
            if entry["dense_rank"] is None:
                entry["dense_rank"] = candidate.dense_rank or candidate.rank

        for candidate in sparse_result.candidates:
            chunk_id = candidate.chunk.chunk_id
            entry = fused.setdefault(
                chunk_id,
                {"chunk": candidate.chunk, "dense_rank": None, "sparse_rank": None},
            )
            if entry["sparse_rank"] is None:
                entry["sparse_rank"] = candidate.sparse_rank or candidate.rank

        ranked: list[tuple[str, dict, float]] = []
        for chunk_id, entry in fused.items():
            score = 0.0
            if entry["dense_rank"] is not None:
                score += 1.0 / (self.rrf_k + entry["dense_rank"])
            if entry["sparse_rank"] is not None:
                score += 1.0 / (self.rrf_k + entry["sparse_rank"])
            ranked.append((chunk_id, entry, score))

        # Stable tie-breaking makes evaluation and tests reproducible.
        ranked.sort(
            key=lambda item: (
                -item[2],
                item[1]["dense_rank"] or math.inf,
                item[1]["sparse_rank"] or math.inf,
                item[0],
            )
        )

        candidates: list[RetrievalCandidate] = []
        trace_candidates: list[RetrievalTraceCandidate] = []
        for rank, (chunk_id, entry, score) in enumerate(ranked, start=1):
            accepted = rank <= top_k
            if accepted:
                candidates.append(
                    RetrievalCandidate(
                        chunk=entry["chunk"],
                        retriever="hybrid",
                        rank=rank,
                        dense_rank=entry["dense_rank"],
                        sparse_rank=entry["sparse_rank"],
                        rrf_score=score,
                    )
                )
            trace_candidates.append(
                RetrievalTraceCandidate(
                    chunk_id=chunk_id,
                    rank=rank,
                    raw_score=None,
                    accepted=accepted,
                    filter_reason=None if accepted else "beyond_top_k",
                )
            )

        elapsed_ms = (perf_counter() - started) * 1000
        trace = build_retrieval_trace(
            query=query,
            candidate_count=len(ranked),
            returned_count=len(candidates),
            elapsed_ms=elapsed_ms,
            candidates=trace_candidates,
            filter_reasons=(
                {"beyond_top_k": len(ranked) - len(candidates)}
                if len(ranked) > len(candidates)
                else {}
            ),
            retrieval_mode="hybrid",
            parameters={
                "top_k": top_k,
                "candidate_k": candidate_k,
                "candidate_multiplier": self.candidate_multiplier,
                "rrf_k": self.rrf_k,
                "fusion": "reciprocal_rank_fusion",
                "dense_min_score": dense_threshold,
                "sparse_min_score": None,
                "filters": filters or {},
                "dense_trace_id": dense_result.trace.trace_id,
                "sparse_trace_id": sparse_result.trace.trace_id,
                "dense_candidate_count": len(dense_result.candidates),
                "sparse_candidate_count": len(sparse_result.candidates),
                "unique_candidate_count": len(ranked),
            },
        )
        return RetrievalResult(candidates=tuple(candidates), trace=trace)

    def close(self) -> None:
        """Close both underlying retrievers."""
        self.dense_retriever.close()
        self.sparse_retriever.close()
