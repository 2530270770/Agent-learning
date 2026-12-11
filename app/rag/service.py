"""RAG application service used by Agent tools and offline evaluation."""
from functools import lru_cache

from app.knowledge.context import format_retrieved_context, limit_context_by_tokens
from app.rag.retriever import KnowledgeRetriever


@lru_cache(maxsize=1) # 代码虽然在每次调用工具时都创建, 但实际使用的是缓存的 Retriever
def get_retriever() -> KnowledgeRetriever:
    return KnowledgeRetriever()


class RAGService:
    def __init__(self, retriever: KnowledgeRetriever | None = None):
        self.retriever = retriever or get_retriever()

    def retrieve(self, query: str, top_k: int = 5, min_score: float = 0.40) -> list[dict]:
        return self.retriever.retrieve(query, top_k=top_k, min_score=min_score)

    def retrieve_context(self, query: str, top_k: int = 5, min_score: float = 0.40, max_tokens: int = 4000) -> str:
        results = self.retrieve(query, top_k=top_k, min_score=min_score)
        bounded = limit_context_by_tokens(results, max_tokens=max_tokens)
        return format_retrieved_context(bounded)
