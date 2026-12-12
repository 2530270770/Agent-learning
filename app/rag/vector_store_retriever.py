"""DenseRetriever adapter backed by the backend-neutral VectorStore."""

from __future__ import annotations

import math
from time import perf_counter
from typing import Any

from app.knowledge.embeddings import EmbeddingModel
from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTraceCandidate,
)
from app.rag.retrieval_utils import score_filter_reason, validate_min_score
from app.rag.tracing import build_retrieval_trace
from app.rag.vector_store import VectorStore


class VectorStoreDenseRetriever:
    """Keep RAG ranking/trace policy above the FAISS/Milvus storage adapters."""

    def __init__(
        self,
        store: VectorStore,
        *,
        embedding_model: EmbeddingModel | None = None,
    ):
        self.store = store
        self.embedding_model = embedding_model or EmbeddingModel()
        self.score_metric = store.metric_type
        self.score_direction = store.score_direction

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
        threshold = validate_min_score(min_score)

        query_vector = self.embedding_model.encode_query(query)[0]
        query_vector = (
            query_vector.tolist()
            if callable(getattr(query_vector, "tolist", None))
            else list(query_vector)
        )
        started = perf_counter()
        # VectorStore exposes a backend-neutral primitive. Metadata filters are
        # applied here so both adapters have identical semantics.
        hits = self.store.search(query_vector, top_k=max(top_k * 10, top_k) if filters else top_k)
        candidates: list[RetrievalCandidate] = []
        trace_candidates: list[RetrievalTraceCandidate] = []
        filter_reasons: dict[str, int] = {}

        for rank, hit in enumerate(hits, start=1):
            payload = dict(hit.payload)
            content = str(payload.get("content") or "")
            chunk = ChunkRecord.from_document(content, payload, fallback_rank=rank - 1)
            score = float(hit.score)

            if filters and any(
                payload.get(key) not in value
                if isinstance(value, (list, tuple, set))
                else payload.get(key) != value
                for key, value in filters.items()
            ):
                reason = "metadata_filter"
            else:
                reason = score_filter_reason(score, threshold, self.score_direction)

            accepted = reason is None and len(candidates) < top_k
            if reason is None and not accepted:
                reason = "beyond_top_k"
            if accepted:
                candidates.append(
                    RetrievalCandidate(
                        chunk=chunk,
                        retriever="dense",
                        rank=rank,
                        raw_score=score,
                        score_metric=self.score_metric,
                        score_direction=self.score_direction,
                        dense_rank=rank,
                    )
                )
            else:
                filter_reasons[reason] = filter_reasons.get(reason, 0) + 1
            trace_candidates.append(
                RetrievalTraceCandidate(
                    chunk_id=chunk.chunk_id,
                    rank=rank,
                    raw_score=score if math.isfinite(score) else None,
                    accepted=accepted,
                    filter_reason=reason,
                )
            )

        elapsed_ms = (perf_counter() - started) * 1000
        trace = build_retrieval_trace(
            query=query,
            candidate_count=len(hits),
            returned_count=len(candidates),
            elapsed_ms=elapsed_ms,
            candidates=trace_candidates,
            filter_reasons=filter_reasons,
            parameters={
                "top_k": top_k,
                "min_score": threshold,
                "score_metric": self.score_metric,
                "score_direction": self.score_direction,
                "filters": filters or {},
            },
        )
        return RetrievalResult(candidates=tuple(candidates), trace=trace)

    def close(self) -> None:
        self.store.close()
