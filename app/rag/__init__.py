"""Stable retrieval contracts and application services."""

from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTrace,
)
from app.rag.dense_retriever import DenseRetriever

__all__ = [
    "ChunkRecord",
    "DenseRetriever",
    "RetrievalCandidate",
    "RetrievalResult",
    "RetrievalTrace",
]
