"""Composition root for selecting the configured dense retrieval backend."""

from functools import lru_cache

from app.config import settings
from app.knowledge.embeddings import EmbeddingModel
from app.rag.dense_retriever import DenseRetriever
from app.rag.vector_store_factory import create_vector_store


@lru_cache(maxsize=1)
def get_dense_retriever() -> DenseRetriever:
    # Both indexing and querying now use the same VectorStore factory and the
    # same BGE embedding implementation/instruction.
    embedding_model = EmbeddingModel()
    dimension = embedding_model.model.get_sentence_embedding_dimension()
    store = create_vector_store(dimension=int(dimension))
    return VectorStoreDenseRetriever(store, embedding_model=embedding_model)


def get_retriever() -> DenseRetriever:
    """Backward-compatible factory name for older application imports."""
    return get_dense_retriever()


def close_dense_retriever() -> None:
    """Close the cached backend during application shutdown, if it was created."""
    if get_dense_retriever.cache_info().currsize == 0:
        return
    retriever = get_dense_retriever()
    close = getattr(retriever, "close", None)
    if callable(close):
        close()
    get_dense_retriever.cache_clear()


from app.rag.vector_store_retriever import VectorStoreDenseRetriever
