"""Milvus-native BM25 Sparse Retriever adapter."""

from __future__ import annotations

import math
from time import perf_counter
from typing import Any, Mapping, Protocol, runtime_checkable

from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTraceCandidate,
)
from app.rag.retrieval_utils import score_filter_reason, validate_min_score
from app.rag.tracing import build_retrieval_trace
from app.rag.vector_store import VectorSearchHit


@runtime_checkable
class SparseVectorStore(Protocol):
    """Minimal storage contract required by the BM25 retriever."""

    def search_sparse(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
    ) -> list[VectorSearchHit]:
        ...

    def close(self) -> None:
        ...


class MilvusSparseRetriever:
    """Pass raw query text to Milvus BM25 Function; no query embedding is needed."""

    def __init__(self, store: SparseVectorStore):
        self.store = store

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        min_score: float | None = None,
    ) -> RetrievalResult:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空，且必须是字符串")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k 必须是正整数")

        threshold = validate_min_score(min_score)
        started = perf_counter()
        hits = self.store.search_sparse(query, top_k=top_k, filters=filters)

        candidates: list[RetrievalCandidate] = []
        trace_candidates: list[RetrievalTraceCandidate] = []
        reasons: dict[str, int] = {}

        for rank, hit in enumerate(hits, start=1):
            payload = dict(hit.payload)
            content = str(payload.get("content") or "")
            chunk = ChunkRecord.from_document(
                content, payload, fallback_rank=rank - 1
            )
            score = float(hit.score)
            reason = score_filter_reason(
                score, threshold, "higher_is_better"
            )
            accepted = reason is None and len(candidates) < top_k
            if reason is None and not accepted:
                reason = "beyond_top_k"

            if accepted:
                candidates.append(
                    RetrievalCandidate(
                        chunk=chunk,
                        retriever="sparse",
                        rank=rank,
                        raw_score=score,
                        score_metric="BM25",
                        score_direction="higher_is_better",
                        sparse_rank=rank,
                    )
                )
            else:
                reasons[reason] = reasons.get(reason, 0) + 1

            trace_candidates.append(
                RetrievalTraceCandidate(
                    chunk_id=chunk.chunk_id,
                    rank=rank,
                    raw_score=score if math.isfinite(score) else None,
                    accepted=accepted,
                    filter_reason=reason,
                )
            )

        trace = build_retrieval_trace(
            query=query,
            candidate_count=len(hits),
            returned_count=len(candidates),
            elapsed_ms=(perf_counter() - started) * 1000,
            candidates=trace_candidates,
            filter_reasons=reasons,
            retrieval_mode="sparse",
            parameters={
                "top_k": top_k,
                "min_score": threshold,
                "score_metric": "BM25",
                "score_direction": "higher_is_better",
                "filters": filters or {},
                "analyzer": "chinese",
            },
        )
        return RetrievalResult(
            candidates=tuple(candidates),
            trace=trace,
        )

    def close(self) -> None:
        self.store.close()
