"""Backend-agnostic reranking adapters for retrieval candidates."""

from __future__ import annotations

import math
from threading import Lock
from time import perf_counter
from typing import Any, Sequence

from sentence_transformers import CrossEncoder

from app.rag.contracts import (
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTraceCandidate,
    deduplicate_candidates_by_content,
)
from app.rag.interfaces import Reranker, Retriever, build_retrieval_trace


class CrossEncoderReranker:
    """Lazy-loaded Sentence-Transformers CrossEncoder implementation."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        batch_size: int = 16,
        max_length: int = 1024,
        device: str | None = None,
    ) -> None:
        if batch_size <= 0 or max_length <= 0:
            raise ValueError("batch_size 和 max_length 必须是正整数")
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self._model: CrossEncoder | None = None
        self._model_lock = Lock()

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    kwargs: dict[str, Any] = {"max_length": self.max_length}
                    if self.device:
                        kwargs["device"] = self.device
                    self._model = CrossEncoder(self.model_name, **kwargs)
        assert self._model is not None
        return self._model

    def score(
        self, query: str, candidates: Sequence[RetrievalCandidate]
    ) -> list[float]:
        if not candidates:
            return []
        pairs = [(query, item.chunk.content) for item in candidates]
        values = self._get_model().predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        scores = [float(value) for value in values]
        if len(scores) != len(candidates):
            raise RuntimeError(
                "Reranker 返回分数数量与候选数量不一致："
                f"{len(scores)} != {len(candidates)}"
            )
        if any(not math.isfinite(value) for value in scores):
            raise RuntimeError("Reranker 返回了非有限分数")
        return scores


class RerankingRetriever:
    """Over-fetch candidates, rerank them, and preserve every previous stage."""

    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        *,
        candidate_multiplier: int = 3,
    ) -> None:
        if (
            isinstance(candidate_multiplier, bool)
            or not isinstance(candidate_multiplier, int)
            or candidate_multiplier < 1
        ):
            raise ValueError("candidate_multiplier 必须是大于等于 1 的整数")
        self.retriever = retriever
        self.reranker = reranker
        self.candidate_multiplier = candidate_multiplier

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict | None = None,
        min_score: float | None = None,
    ) -> RetrievalResult:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k 必须是正整数")

        started = perf_counter()
        candidate_k = top_k * self.candidate_multiplier
        original = self.retriever.retrieve(
            query,
            top_k=candidate_k,
            filters=filters,
            min_score=min_score,
        )
        retrieved_candidates = list(original.candidates)
        unique_candidates, duplicate_count = deduplicate_candidates_by_content(
            retrieved_candidates
        )
        candidates = list(unique_candidates)
        scores = self.reranker.score(query, candidates)
        if len(scores) != len(candidates):
            raise RuntimeError(
                "Reranker 返回分数数量与候选数量不一致："
                f"{len(scores)} != {len(candidates)}"
            )
        if any(not math.isfinite(float(score)) for score in scores):
            raise RuntimeError("Reranker 返回了非有限分数")

        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda pair: (
                -float(pair[1]),
                pair[0].rank,
                pair[0].chunk.chunk_id,
            ),
        )
        selected = ranked[:top_k]
        output = tuple(
            candidate.model_copy(
                update={
                    "retrieval_rank": candidate.rank,
                    "rank": rank,
                    "rerank_score": float(score),
                }
            )
            for rank, (candidate, score) in enumerate(selected, start=1)
        )
        trace_candidates = [
            RetrievalTraceCandidate(
                chunk_id=candidate.chunk.chunk_id,
                rank=rank,
                raw_score=float(score),
                accepted=True,
            )
            for rank, (candidate, score) in enumerate(selected, start=1)
        ]
        elapsed_ms = (perf_counter() - started) * 1000
        trace = build_retrieval_trace(
            query=query,
            candidate_count=len(retrieved_candidates),
            returned_count=len(output),
            elapsed_ms=elapsed_ms,
            candidates=trace_candidates,
            filter_reasons={
                "duplicate_content_candidates": duplicate_count,
                "beyond_final_top_k": max(len(candidates) - len(output), 0),
            },
            retrieval_mode=f"{original.trace.retrieval_mode}+rerank",
            parameters={
                "reranker": type(self.reranker).__name__,
                "candidate_multiplier": self.candidate_multiplier,
                "candidate_k": candidate_k,
                "input_candidate_count": len(retrieved_candidates),
                "unique_candidate_count": len(candidates),
                "duplicate_content_count": duplicate_count,
                "base_trace_id": original.trace.trace_id,
                "base_retrieval_mode": original.trace.retrieval_mode,
            },
        )
        return RetrievalResult(
            candidates=output,
            trace=trace,
            stage_traces=(*original.stage_traces, original.trace),
        )

    def close(self) -> None:
        self.retriever.close()
        close = getattr(self.reranker, "close", None)
        if callable(close):
            close()
