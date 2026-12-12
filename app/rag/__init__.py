"""Stable retrieval contracts, vector storage abstractions, and services."""

from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTrace,
)
from app.rag.dense_retriever import DenseRetriever
from app.rag.vector_store import VectorRecord, VectorSearchHit, VectorStore

__all__ = [
    "ChunkRecord",
    "DenseRetriever",
    "RetrievalCandidate",
    "RetrievalResult",
    "RetrievalTrace",
    "VectorRecord",
    "VectorSearchHit",
    "VectorStore",
]
