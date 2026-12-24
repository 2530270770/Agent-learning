"""Build deterministic L1/L2/L3 chunks from loaded knowledge documents."""

from __future__ import annotations

import hashlib
import json
from typing import Iterable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.knowledge.chunk_models import ChunkNode
from app.knowledge.loader import KnowledgeDocument
from app.knowledge.splitter import _split_markdown_sections


class HierarchicalSplitter:
    """Create document roots, parent chunks, and retrieval leaf chunks.

    L1: one root for each loaded KnowledgeDocument (a PDF page is a document
        unit because the current loader emits one KnowledgeDocument per page).
    L2: section-aware parent chunks, bounded by parent_chunk_size.
    L3: leaf chunks split from each L2 parent and intended for retrieval.

    This class deliberately does not write to Milvus or PostgreSQL. It only
    defines the hierarchy; storage and retrieval integration are later steps.
    """

    def __init__(
        self,
        *,
        parent_chunk_size: int = 2000,
        leaf_chunk_size: int = 500,
        leaf_chunk_overlap: int = 80,
    ) -> None:
        if parent_chunk_size <= 0:
            raise ValueError("parent_chunk_size 必须大于 0")
        if leaf_chunk_size <= 0:
            raise ValueError("leaf_chunk_size 必须大于 0")
        if leaf_chunk_overlap < 0 or leaf_chunk_overlap >= leaf_chunk_size:
            raise ValueError(
                "leaf_chunk_overlap 必须大于等于 0 且小于 leaf_chunk_size"
            )
        if parent_chunk_size < leaf_chunk_size:
            raise ValueError("parent_chunk_size 不能小于 leaf_chunk_size")

        self.parent_chunk_size = parent_chunk_size
        self.leaf_chunk_size = leaf_chunk_size
        self.leaf_chunk_overlap = leaf_chunk_overlap
        self.chunker_version = (
            f"hierarchical-v1:p{parent_chunk_size}:"
            f"l{leaf_chunk_size}:o{leaf_chunk_overlap}"
        )
        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=0,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
            length_function=len,
        )
        self._leaf_splitter = RecursiveCharacterTextSplitter(
            chunk_size=leaf_chunk_size,
            chunk_overlap=leaf_chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
            length_function=len,
        )

    @staticmethod
    def _hash(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    @staticmethod
    def _stable_id(prefix: str, *parts: str) -> str:
        payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
        return f"{prefix}_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _scope(metadata: dict) -> dict:
        """Copy known authorization scope without inventing defaults."""
        return {
            "tenant_id": metadata.get("tenant_id"),
            "user_id": metadata.get("user_id"),
            "owner_id": metadata.get("owner_id"),
            "knowledge_base_id": metadata.get("knowledge_base_id"),
            "acl_tags": tuple(metadata.get("acl_tags") or ()),
        }

    def split_documents(
        self, documents: Iterable[KnowledgeDocument]
    ) -> list[ChunkNode]:
        """Return nodes ordered by document, then L1, L2, and L3."""
        result: list[ChunkNode] = []
        for document in documents:
            result.extend(self._split_one(document))
        return result

    def _split_one(self, document: KnowledgeDocument) -> list[ChunkNode]:
        content = document.content.strip()
        if not content:
            return []

        metadata = dict(document.metadata)
        source = str(metadata.get("source") or "unknown")
        page = int(metadata["page"]) if metadata.get("page") is not None else None
        document_id = str(
            metadata.get("document_id") or self._stable_id("doc", source)
        )
        content_hash = self._hash(content)
        document_version_id = str(
            metadata.get("document_version_id")
            or self._stable_id("ver", source, content_hash)
        )
        scope = self._scope(metadata)

        # Root identity is independent of chunk sizes, so tuning L2/L3
        # boundaries does not change the identity of the source document.
        root_id = self._stable_id(
            "chunk", document_version_id, "L1", str(page or ""), content_hash
        )
        root = ChunkNode(
            chunk_id=root_id,
            document_id=document_id,
            document_version_id=document_version_id,
            content=content,
            source=source,
            chunk_level=1,
            chunk_index=0,
            content_hash=content_hash,
            chunker_version=self.chunker_version,
            root_chunk_id=root_id,
            page=page,
            section_path=None,
            metadata={**metadata, "chunk_level": 1},
            **scope,
        )
        nodes = [root]

        is_markdown = source.lower().endswith((".md", ".markdown"))
        sections = (
            _split_markdown_sections(content)
            if is_markdown
            else [("", content)]
        )
        if not sections:
            sections = [("", content)]

        parent_index = 0
        leaf_index_by_parent: dict[str, int] = {}
        for section_path, section_content in sections:
            section_content = section_content.strip()
            if not section_content:
                continue
            parent_texts = self._parent_splitter.split_text(section_content)
            for parent_text in parent_texts:
                parent_text = parent_text.strip()
                if not parent_text:
                    continue

                # Match the legacy splitter's section prefix so retrieval text
                # remains self-describing when indexed as a leaf.
                parent_content = (
                    f"【{section_path}】\n{parent_text}"
                    if section_path
                    else parent_text
                )
                parent_hash = self._hash(parent_content)
                parent_id = self._stable_id(
                    "chunk",
                    document_version_id,
                    self.chunker_version,
                    "L2",
                    root_id,
                    str(parent_index),
                    parent_hash,
                )
                parent = ChunkNode(
                    chunk_id=parent_id,
                    document_id=document_id,
                    document_version_id=document_version_id,
                    content=parent_content,
                    source=source,
                    chunk_level=2,
                    chunk_index=parent_index,
                    content_hash=parent_hash,
                    chunker_version=self.chunker_version,
                    parent_chunk_id=root_id,
                    root_chunk_id=root_id,
                    page=page,
                    section_path=section_path or None,
                    metadata={
                        **metadata,
                        "chunk_level": 2,
                        "section_path": section_path or None,
                    },
                    **scope,
                )
                nodes.append(parent)

                leaf_texts = self._leaf_splitter.split_text(parent_content)
                leaf_index_by_parent[parent_id] = 0
                for leaf_text in leaf_texts:
                    leaf_text = leaf_text.strip()
                    if not leaf_text:
                        continue
                    leaf_index = leaf_index_by_parent[parent_id]
                    leaf_hash = self._hash(leaf_text)
                    leaf_id = self._stable_id(
                        "chunk",
                        document_version_id,
                        self.chunker_version,
                        "L3",
                        parent_id,
                        str(leaf_index),
                        leaf_hash,
                    )
                    nodes.append(
                        ChunkNode(
                            chunk_id=leaf_id,
                            document_id=document_id,
                            document_version_id=document_version_id,
                            content=leaf_text,
                            source=source,
                            chunk_level=3,
                            chunk_index=leaf_index,
                            content_hash=leaf_hash,
                            chunker_version=self.chunker_version,
                            parent_chunk_id=parent_id,
                            root_chunk_id=root_id,
                            page=page,
                            section_path=section_path or None,
                            metadata={
                                **metadata,
                                "chunk_level": 3,
                                "section_path": section_path or None,
                                "parent_chunk_id": parent_id,
                                "root_chunk_id": root_id,
                            },
                            **scope,
                        )
                    )
                    leaf_index_by_parent[parent_id] += 1
                parent_index += 1

        # Keep the output grouped by level: callers can persist all roots,
        # then all parents, then all retrieval leaves in separate stores.
        return [
            nodes[0],
            *sorted(
                nodes[1:],
                key=lambda node: (
                    node.chunk_level,
                    node.chunk_index,
                    node.parent_chunk_id or "",
                ),
            ),
        ]


def split_documents_hierarchical(
    documents: Iterable[KnowledgeDocument],
    *,
    parent_chunk_size: int = 2000,
    leaf_chunk_size: int = 500,
    leaf_chunk_overlap: int = 80,
) -> list[ChunkNode]:
    """Convenience function for callers that do not need a splitter instance."""
    return HierarchicalSplitter(
        parent_chunk_size=parent_chunk_size,
        leaf_chunk_size=leaf_chunk_size,
        leaf_chunk_overlap=leaf_chunk_overlap,
    ).split_documents(documents)
