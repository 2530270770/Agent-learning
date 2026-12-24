"""Backend-neutral dense retrieval contract."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.rag.contracts import RetrievalResult


@runtime_checkable
class DenseRetriever(Protocol):
    """Common contract implemented by FAISS and Milvus dense adapters.

    Adapters return the existing RetrievalResult rather than a bare list so
    RetrievalTrace remains available to evaluation and observability.
    """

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
