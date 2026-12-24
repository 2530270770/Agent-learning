"""Backend-agnostic retrieval contract consumed by application services."""

from typing import Protocol, runtime_checkable

from app.rag.contracts import RetrievalResult


@runtime_checkable
class Retriever(Protocol):
    """Common interface implemented by dense, sparse, and hybrid retrievers."""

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
