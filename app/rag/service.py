"""RAG application service; depends only on the DenseRetriever contract."""

from app.knowledge.context import format_retrieved_context, limit_context_by_tokens
from app.rag.contracts import RetrievalResult
from app.rag.dense_retriever import DenseRetriever
from app.rag.factory import get_dense_retriever


class RAGService:
    def __init__(self, retriever: DenseRetriever | None = None):
        self.retriever = retriever if retriever is not None else get_dense_retriever()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = 0.40,
        filters: dict | None = None,
    ) -> RetrievalResult:
        """Return structured candidates and trace from the configured adapter."""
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
