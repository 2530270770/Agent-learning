"""Application-level errors raised by retrieval infrastructure."""


class VectorStoreError(RuntimeError):
    """Base error for vector-store operations."""


class VectorStoreUnavailableError(VectorStoreError):
    """The configured vector database cannot be reached or used."""


class VectorSearchError(VectorStoreError):
    """A vector search failed after the backend was reached."""
