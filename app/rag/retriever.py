"""LangChain FAISS adapter and the single retrieval implementation."""
import math
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.loader import load_documents
from app.knowledge.splitter import split_documents


class ProjectEmbeddings(Embeddings):
    """Adapt BGE embeddings while preserving the project's query instruction."""

    def __init__(self, model: EmbeddingModel | None = None):
        self.model = model if model is not None else EmbeddingModel()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode_documents(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode_query(text)[0].tolist()


def load_and_split(
    source_dir: str | Path,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Document]:
    loaded = load_documents(Path(source_dir))
    chunks = split_documents(
        loaded, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return [
        Document(page_content=chunk.content, metadata=chunk.metadata)
        for chunk in chunks
    ]


def build_vector_store(
    documents: list[Document],
    index_dir: str | Path,
    embeddings: Embeddings | None = None,
) -> FAISS:
    if not documents:
        raise ValueError("documents 不能为空")
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    store = FAISS.from_documents(
        documents,
        embeddings if embeddings is not None else ProjectEmbeddings(),
        normalize_L2=False,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    store.save_local(str(index_dir))
    return store


def load_vector_store(
    index_dir: str | Path,
    embeddings: Embeddings | None = None,
) -> FAISS:
    return FAISS.load_local(
        str(index_dir),
        embeddings if embeddings is not None else ProjectEmbeddings(),
        allow_dangerous_deserialization=True,
        normalize_L2=False,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )


class KnowledgeRetriever:
    """Project-level retriever; Agent and evaluation must use this same class."""

    def __init__(
        self,
        store: FAISS | None = None,
        index_dir: str | Path = "data/index/langchain_faiss",
    ):
        self.store = store if store is not None else load_vector_store(index_dir)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.40,
    ) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空，且必须是字符串")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k 必须是正整数")
        try:
            threshold = float(min_score)
        except (TypeError, ValueError) as exc:
            raise ValueError("min_score 必须是有限数值") from exc
        if not math.isfinite(threshold):
            raise ValueError("min_score 必须是有限数值")

        pairs = self.store.similarity_search_with_score(query, k=top_k)
        results = []
        for document, raw_score in pairs:
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(score) or score < threshold:
                continue
            results.append({
                **document.metadata,
                "content": document.page_content,
                "score": score,
            })
        return results
