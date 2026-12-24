"""Storage contract for hierarchical parent chunks.

Only L1/L2 nodes belong in ParentStore. Retrieval leaves (L3) remain in
VectorStore/Milvus and point back to their parent IDs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from app.knowledge.chunk_models import ChunkNode


@runtime_checkable
class ParentStore(Protocol):
    """Backend-neutral CRUD contract for L1/L2 chunk context."""

    def upsert(self, nodes: Sequence[ChunkNode]) -> None:
        """Insert or replace parent nodes by their stable chunk IDs."""
        ...

    def get_many(
        self,
        chunk_ids: Sequence[str],
        *,
        filters: Mapping[str, object] | None = None,
    ) -> dict[str, ChunkNode]:
        """Return matching nodes keyed by chunk_id; missing IDs are omitted."""
        ...

    def delete_document_version(
        self,
        document_version_id: str,
        *,
        filters: Mapping[str, object] | None = None,
    ) -> int:
        """Delete all stored parents for one immutable document version."""
        ...

    def close(self) -> None:
        """Release backend resources."""
        ...
