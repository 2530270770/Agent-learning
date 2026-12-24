"""RAG application service depending on the backend-agnostic Retriever contract."""

from app.knowledge.context import format_retrieved_context, limit_context_by_tokens
from app.rag.contracts import RetrievalResult
from app.rag.factory import get_hybrid_retriever
from app.rag.retriever import Retriever


class RAGService:
    def __init__(self, retriever: Retriever | None = None):
        # Agent tools keep using RAGService; hybrid is the default retrieval path.
        self.retriever = retriever if retriever is not None else get_hybrid_retriever()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = 0.40,
        filters: dict | None = None,
    ) -> RetrievalResult:
        """Return structured candidates and trace from the configured retriever."""
        return self.retriever.retrieve(
            query,
            top_k=top_k,
            min_score=min_score,
            filters=filters,
        )

    def retrieve_context(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = 0.40,
        max_tokens: int = 10000,
        filters: dict | None = None,
    ) -> str:
        """Project structured results into the bounded text shown to the Agent."""
        result = self.retrieve(
            query,
            top_k=top_k,
            min_score=min_score,
            filters=filters,
        )
        legacy_rows = result.to_legacy_dicts()
        bounded = limit_context_by_tokens(legacy_rows, max_tokens=max_tokens)
        return format_retrieved_context(bounded)
