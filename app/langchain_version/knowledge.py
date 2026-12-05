"""LangChain Document, FAISS vector store and retrieval adapter."""
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.loader import load_documents
from app.knowledge.splitter import split_documents


class ProjectEmbeddings(Embeddings):
    """Adapt BGE while preserving the project's query instruction."""
    def __init__(self, model: EmbeddingModel | None = None):
        self.model = model or EmbeddingModel()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode_documents(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode_query(text)[0].tolist()


def load_and_split(source_dir: str | Path, chunk_size: int = 500, chunk_overlap: int = 80) -> list[Document]:
    """Reuse existing TXT/Markdown/PDF/DOCX loaders and return LangChain Documents."""
    loaded = load_documents(Path(source_dir))
    chunks = split_documents(loaded, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [Document(page_content=item.content, metadata=item.metadata) for item in chunks]


def build_vector_store(documents: list[Document], index_dir: str | Path, embeddings: Embeddings | None = None) -> FAISS:
    if not documents:
        raise ValueError("documents 不能为空")
    store = FAISS.from_documents(
        documents,
        embeddings or ProjectEmbeddings(),
        normalize_L2=False,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    store.save_local(str(index_dir))
    return store


def load_vector_store(index_dir: str | Path, embeddings: Embeddings | None = None) -> FAISS:
    # Only load indexes created by this project or another trusted source.
    return FAISS.load_local(
        str(index_dir),
        embeddings or ProjectEmbeddings(),
        allow_dangerous_deserialization=True,
        normalize_L2=False,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )


class KnowledgeRetriever:
    def __init__(self, store: FAISS | None = None, index_dir: str | Path = "data/index/langchain_faiss"):
        self.store = store or load_vector_store(index_dir)

    def retrieve(self, query: str, top_k: int = 5, min_score: float = 0.40) -> list[dict]:
        if not query.strip():
            raise ValueError("query 不能为空")
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        pairs = self.store.similarity_search_with_score(query, k=top_k)
        results = []
        for document, score in pairs:
            if float(score) < min_score:
                continue
            results.append({**document.metadata, "content": document.page_content, "score": float(score)})
        return results


def format_context(results: list[dict]) -> str:
    if not results:
        return "没有检索到相关资料。"
    blocks = []
    for i, item in enumerate(results, 1):
        source = item.get("source", "未知来源")
        page = item.get("page")
        location = f"来源：{source}" + (f"，页码：{page}" if page is not None else "")
        blocks.append(f"[资料{i}]\n{location}\n内容：\n{item['content']}\n相关度分数：{item['score']:.4f}")
    return "\n\n".join(blocks)
