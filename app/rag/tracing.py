"""Helpers for constructing content-free RetrievalTrace records."""

from __future__ import annotations

from uuid import uuid4

from app.rag.contracts import RetrievalTrace, RetrievalTraceCandidate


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
