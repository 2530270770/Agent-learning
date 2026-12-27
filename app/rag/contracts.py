"""Stable data contracts shared by retrieval, ranking, tracing, and evaluation."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _stable_id(prefix: str, *parts: str) -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{prefix}_{digest}"


class ChunkRecord(BaseModel):
    """A content chunk with stable document, version, and chunk identity."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    document_id: str
    document_version_id: str
    content: str
    source: str
    chunk_index: int = Field(ge=0)
    page: int | None = None
    section_path: str | None = None
    parent_chunk_id: str | None = None
    root_chunk_id: str | None = None
    chunk_level: int = Field(default=1, ge=1)
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_document(
        cls,
        content: str,
        metadata: dict[str, Any],
        *,
        fallback_rank: int = 0,
    ) -> ChunkRecord:
        """Build a record from current FAISS / Milvus metadata."""
        source = str(metadata.get("source") or "unknown")
        section = metadata.get("section_path") or metadata.get("section")
        page = metadata.get("page")
        chunk_index = metadata.get("chunk_index", fallback_rank)
        try:
            chunk_index = int(chunk_index)
        except (TypeError, ValueError):
            chunk_index = fallback_rank
        chunk_index = max(chunk_index, 0)

        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        document_id = str(metadata.get("document_id") or _stable_id("doc", source))
        version_id = str(
            metadata.get("document_version_id")
            or _stable_id("legacyver", source)
        )
        chunk_id = str(
            metadata.get("chunk_id")
            or _stable_id(
                "chunk",
                version_id,
                str(metadata.get("chunker_version") or "legacy"),
                str(chunk_index),
                str(page or ""),
                str(section or ""),
                content_hash,
            )
        )
        return cls(
            chunk_id=chunk_id,
            document_id=document_id,
            document_version_id=version_id,
            content=content,
            source=source,
            chunk_index=chunk_index,
            page=int(page) if page is not None else None,
            section_path=str(section) if section else None,
            parent_chunk_id=metadata.get("parent_chunk_id"),
            root_chunk_id=metadata.get("root_chunk_id"),
            chunk_level=int(metadata.get("chunk_level") or 1),
            content_hash=str(metadata.get("content_hash") or content_hash),
            metadata=dict(metadata),
        )


class RetrievalCandidate(BaseModel):
    """One chunk's position and score in a specific retrieval/ranking stage."""

    model_config = ConfigDict(frozen=True)

    chunk: ChunkRecord
    retriever: str = "dense"
    rank: int = Field(ge=1)
    # Rank before the final reranker; rank always describes the current result order.
    retrieval_rank: int | None = Field(default=None, ge=1)
    raw_score: float | None = None
    score_metric: Literal["IP", "COSINE", "L2", "BM25"] | None = None
    score_direction: Literal["higher_is_better", "lower_is_better"] | None = None
    dense_rank: int | None = Field(default=None, ge=1)
    sparse_rank: int | None = Field(default=None, ge=1)
    rrf_score: float | None = None
    rerank_score: float | None = None

    @field_validator("raw_score", "rrf_score", "rerank_score")
    @classmethod
    def validate_finite_scores(cls, value: float | None) -> float | None:
        if value is not None:
            import math

            if not math.isfinite(value):
                raise ValueError("score 必须是有限数值")
        return value

    def to_legacy_dict(self) -> dict[str, Any]:
        """Project the structured candidate into the existing evaluation format."""
        item = dict(self.chunk.metadata)
        item.update(
            {
                "chunk_id": self.chunk.chunk_id,
                "document_id": self.chunk.document_id,
                "document_version_id": self.chunk.document_version_id,
                "content_hash": self.chunk.content_hash,
                "content": self.chunk.content,
                "source": self.chunk.source,
                "chunk_index": self.chunk.chunk_index,
                "page": self.chunk.page,
                "section_path": self.chunk.section_path,
                "score": (
                    self.rerank_score
                    if self.rerank_score is not None
                    else self.raw_score if self.raw_score is not None else self.rrf_score
                ),
                "raw_score": self.raw_score,
                "rrf_score": self.rrf_score,
                "rerank_score": self.rerank_score,
                "retrieval_rank": self.retrieval_rank,
                "dense_rank": self.dense_rank,
                "sparse_rank": self.sparse_rank,
                "score_metric": self.score_metric,
                "score_direction": self.score_direction,
                "rank": self.rank,
                "retriever": self.retriever,
            }
        )
        if self.chunk.section_path and "section" not in item:
            item["section"] = self.chunk.section_path
        return item


def deduplicate_candidates_by_content(
    candidates: Sequence[RetrievalCandidate],
) -> tuple[tuple[RetrievalCandidate, ...], int]:
    """Collapse exact duplicate chunks only when their document context also matches.

    The same text may legitimately appear in different sections.
    Those candidates must remain separate. For a duplicate group, retain the
    candidate with the strongest RRF score, then the best retrieval rank.
    """
    best_by_key: dict[tuple[Any, ...], RetrievalCandidate] = {}
    for candidate in candidates:
        chunk = candidate.chunk
        scope = tuple(
            (
                name,
                tuple(value) if isinstance(value, (list, tuple)) else value,
            )
            for name, value in (
                ("tenant_id", chunk.metadata.get("tenant_id")),
                ("user_id", chunk.metadata.get("user_id")),
                ("owner_id", chunk.metadata.get("owner_id")),
                ("knowledge_base_id", chunk.metadata.get("knowledge_base_id")),
                ("acl_tags", chunk.metadata.get("acl_tags")),
            )
        )
        # L3 leaves are content-deduplicated across parent chunks so repeated
        # leaf text cannot inflate sibling merge ratios. L2/L1 nodes represent
        # distinct structural contexts; preserve their stable chunk identities.
        structural_identity = (
            chunk.chunk_id if chunk.chunk_level < 3 else None
        )
        key = (
            chunk.document_version_id,
            chunk.source,
            chunk.chunk_level,
            chunk.section_path,
            scope,
            structural_identity,
            chunk.content_hash,
        )
        previous = best_by_key.get(key)
        if previous is None:
            best_by_key[key] = candidate
            continue
        current_score = candidate.rrf_score
        previous_score = previous.rrf_score
        if (
            (current_score is not None and previous_score is None)
            or (
                current_score is not None
                and previous_score is not None
                and current_score > previous_score
            )
            or (
                current_score == previous_score
                and (
                    candidate.rank < previous.rank
                    or (
                        candidate.rank == previous.rank
                        and candidate.chunk.chunk_id < previous.chunk.chunk_id
                    )
                )
            )
        ):
            best_by_key[key] = candidate

    unique = tuple(
        sorted(
            best_by_key.values(),
            key=lambda item: (item.rank, item.chunk.chunk_id),
        )
    )
    return unique, len(candidates) - len(unique)


class RetrievalTraceCandidate(BaseModel):
    """Small, content-free trace entry for a candidate considered by retrieval."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    rank: int = Field(ge=1)
    raw_score: float | None = None
    accepted: bool
    filter_reason: str | None = None


class RetrievalTrace(BaseModel):
    """Explainable record of one retrieval operation; deliberately excludes text."""

    model_config = ConfigDict(frozen=True)

    trace_id: str
    query: str
    retrieval_mode: str = "dense"
    candidate_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    filtered_count: int = Field(ge=0)
    elapsed_ms: float = Field(ge=0)
    candidates: tuple[RetrievalTraceCandidate, ...] = ()
    filter_reasons: dict[str, int] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Structured retrieval output with a trace for each completed pipeline stage."""

    model_config = ConfigDict(frozen=True)

    candidates: tuple[RetrievalCandidate, ...]
    trace: RetrievalTrace
    # Previous stage traces are retained verbatim (e.g. RRF before reranking).
    stage_traces: tuple[RetrievalTrace, ...] = ()

    def to_legacy_dicts(self) -> list[dict[str, Any]]:
        """Compatibility projection for prompt formatting and existing metrics."""
        return [candidate.to_legacy_dict() for candidate in self.candidates]


class VectorRecord(BaseModel):
    """A vector plus its stable ID and backend-neutral metadata payload."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    embedding: list[float]
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("embedding")
    @classmethod
    def validate_embedding(cls, value: list[float]) -> list[float]:
        if not value:
            raise ValueError("embedding 不能为空")
        if not all(math.isfinite(float(item)) for item in value):
            raise ValueError("embedding 必须只包含有限数值")
        return [float(item) for item in value]


class VectorSearchHit(BaseModel):
    """Raw vector-store result; ranking policy belongs to Retriever."""

    model_config = ConfigDict(frozen=True)

    id: str
    score: float
    payload: dict[str, Any] = Field(default_factory=dict)
    score_metric: Literal["IP", "COSINE", "L2", "BM25"] = "IP"
    score_direction: Literal["higher_is_better", "lower_is_better"] = (
        "higher_is_better"
    )
