"""Typed data contracts for hierarchical knowledge chunks.

Level 1 is the document root, level 2 is a retrievable-context parent,
and level 3 is the small leaf chunk indexed by vector/sparse retrieval.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


ChunkLevel = Literal[1, 2, 3]


class ChunkNode(BaseModel):
    """One immutable node in a document's L1/L2/L3 chunk hierarchy."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    document_id: str
    document_version_id: str
    content: str
    source: str
    chunk_level: ChunkLevel
    chunk_index: int = Field(ge=0)
    content_hash: str
    chunker_version: str

    # L1 has no parent and is its own root. L2 points to L1.
    # L3 points to L2. Every node carries the same L1 root ID.
    parent_chunk_id: str | None = None
    root_chunk_id: str

    page: int | None = Field(default=None, ge=1)
    section_path: str | None = None

    # Optional authorization scope. These fields are carried forward so
    # later ParentStore reads can apply the same scope as vector retrieval.
    tenant_id: str | None = None
    user_id: str | None = None
    owner_id: str | None = None
    knowledge_base_id: str | None = None
    acl_tags: tuple[str, ...] = ()

    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_hierarchy(self) -> "ChunkNode":
        if self.chunk_level == 1:
            if self.parent_chunk_id is not None:
                raise ValueError("L1 Document Chunk cannot have a parent")
            if self.root_chunk_id != self.chunk_id:
                raise ValueError("L1 root_chunk_id must equal its chunk_id")
        elif self.parent_chunk_id is None:
            raise ValueError("L2/L3 Chunk must have parent_chunk_id")
        if self.chunk_level == 2 and self.root_chunk_id == self.chunk_id:
            raise ValueError("L2 root_chunk_id must point to the L1 root")
        return self

    @property
    def is_leaf(self) -> bool:
        """Whether this node is an L3 retrieval candidate."""
        return self.chunk_level == 3

    @property
    def is_parent(self) -> bool:
        """Whether this node can provide broader context for child chunks."""
        return self.chunk_level in (1, 2)
