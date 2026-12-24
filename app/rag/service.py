"""RAG application service over flat or hierarchical retriever contracts."""

from app.knowledge.context import format_retrieved_context, limit_context_by_tokens
from app.rag.contracts import RetrievalResult
from app.rag.factory import get_hierarchical_hybrid_retriever
from app.rag.retriever import Retriever


class RAGService:
    def __init__(self, retriever: Retriever | None = None):
        # Agent requests use hierarchical retrieval by default. Inject the flat
        # HybridRetriever explicitly when running baseline comparisons.
        self.retriever = (
            retriever if retriever is not None
            else get_hierarchical_hybrid_retriever()
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = 0.40,
        filters: dict | None = None,
    ) -> RetrievalResult:
        return self.retriever.retrieve(
            query, top_k=top_k, min_score=min_score, filters=filters
        )

    def retrieve_context(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = 0.40,
        max_tokens: int = 10000,
        filters: dict | None = None,
    ) -> str:
        result = self.retrieve(
            query, top_k=top_k, min_score=min_score, filters=filters
        )
        bounded = limit_context_by_tokens(
            result.to_legacy_dicts(), max_tokens=max_tokens
        )
        return format_retrieved_context(bounded)
