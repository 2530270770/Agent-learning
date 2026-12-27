"""Backend-agnostic retrieval interfaces and shared ranking helpers."""

from __future__ import annotations

import math
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable
from uuid import uuid4

from app.rag.contracts import (
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTrace,
    RetrievalTraceCandidate,
    VectorSearchHit,
)


@runtime_checkable
class Retriever(Protocol):
    """Common interface implemented by dense, sparse, hybrid, and hierarchical retrievers."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict | None = None,
        min_score: float | None = None,
    ) -> RetrievalResult:
        """Return ranked candidates and an explainable retrieval trace."""
        ...

    def close(self) -> None:
        """Release resources owned by this retriever."""
        ...


@runtime_checkable
class DenseRetriever(Protocol):
    """Common interface implemented by FAISS and Milvus dense adapters."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict | None = None,
        min_score: float | None = 0.40,
    ) -> RetrievalResult:
        """Return ranked dense candidates and a content-free retrieval trace."""
        ...

    def close(self) -> None:
        """Release resources owned by this dense retriever."""
        ...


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


@runtime_checkable
class Reranker(Protocol):
    """Score query-document pairs; larger scores must mean more relevant."""

    def score(
        self, query: str, candidates: Sequence[RetrievalCandidate]
    ) -> list[float]:
        ...


def validate_min_score(value: float | None) -> float | None:
    """Validate a cutoff; direction determines whether it is a minimum or maximum."""
    if value is None:
        return None
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("min_score 必须是有限数值") from exc
    if not math.isfinite(threshold):
        raise ValueError("min_score 必须是有限数值")
    return threshold


def score_filter_reason(
    score: float | None,
    threshold: float | None,
    direction: str,
) -> str | None:
    """Apply a direction-aware cutoff to a backend-native score/distance."""
    if score is None or not math.isfinite(score):
        return "invalid_score"
    if threshold is None:
        return None
    outside = score < threshold if direction == "higher_is_better" else score > threshold
    return "below_min_score" if outside else None


def build_retrieval_trace(
    *,
    query: str,
    candidate_count: int,
    returned_count: int,
    elapsed_ms: float,
    candidates: list[RetrievalTraceCandidate],
    filter_reasons: dict[str, int],
    retrieval_mode: str = "dense",
    parameters: dict | None = None,
) -> RetrievalTrace:
    """Create a trace summary without copying chunk bodies or provider payloads."""
    return RetrievalTrace(
        trace_id=str(uuid4()),
        query=query,
        retrieval_mode=retrieval_mode,
        candidate_count=candidate_count,
        returned_count=returned_count,
        filtered_count=max(candidate_count - returned_count, 0),
        elapsed_ms=max(float(elapsed_ms), 0.0),
        candidates=tuple(candidates),
        filter_reasons=dict(filter_reasons),
        parameters=dict(parameters or {}),
    )
