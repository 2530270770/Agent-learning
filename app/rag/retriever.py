"""FAISS dense retriever and shared document/index helpers."""

import hashlib
import math
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.loader import load_documents
from app.knowledge.splitter import split_documents
from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTraceCandidate,
)
from app.rag.retrieval_utils import score_filter_reason, validate_min_score
from app.rag.tracing import build_retrieval_trace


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
    """Load and split files, attaching deterministic source/version/chunk IDs."""
    source_root = Path(source_dir).resolve()
    if source_root.is_file():
        source_root = source_root.parent

    loaded = load_documents(Path(source_dir))
    chunks = split_documents(
        loaded, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    counters: dict[tuple[str, str, str], int] = {}
    documents = []

    for chunk in chunks:
        metadata = dict(chunk.metadata)
        source = str(metadata.get("source") or "unknown")
        source_path = Path(source).resolve()
        try:
            relative_source = source_path.relative_to(source_root).as_posix()
        except ValueError:
            relative_source = source_path.name

        if source_path.is_file():
            file_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        else:
            file_digest = hashlib.sha256(source.encode("utf-8")).hexdigest()

        page = str(metadata.get("page") or "")
        section = str(metadata.get("section") or "")
        counter_key = (relative_source, page, section)
        chunk_index = counters.get(counter_key, 0)
        counters[counter_key] = chunk_index + 1

        content_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
        document_id = "doc_" + hashlib.sha256(
            relative_source.encode("utf-8")
        ).hexdigest()
        document_version_id = "ver_" + file_digest
        chunker_version = f"recursive-char-v1:{chunk_size}:{chunk_overlap}"
        identity_payload = (
            f"{document_version_id}:{chunker_version}:{chunk_index}:"
            f"{page}:{section}:{content_hash}"
        )
        chunk_id = "chunk_" + hashlib.sha256(
            identity_payload.encode("utf-8")
        ).hexdigest()

        metadata.update(
            {
                "document_id": document_id,
                "document_version_id": document_version_id,
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "chunker_version": chunker_version,
                "content_hash": content_hash,
                "chunk_level": 1,
                "section_path": section or None,
            }
        )
        documents.append(
            Document(page_content=chunk.content, metadata=metadata)
        )
    return documents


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


class FaissDenseRetriever:
    """DenseRetriever adapter backed by the existing FAISS IndexFlatIP store."""

    score_metric = "IP"
    score_direction = "higher_is_better"

    def __init__(
        self,
        store: FAISS | None = None,
        index_dir: str | Path = "data/index/langchain_faiss",
    ):
        self.store = store if store is not None else load_vector_store(index_dir)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict | None = None,
        min_score: float | None = 0.40,
    ) -> RetrievalResult:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空，且必须是字符串")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k 必须是正整数")
        threshold = validate_min_score(min_score)

        started = perf_counter()
        search_kwargs: dict[str, Any] = {"k": top_k}
        if filters:
            search_kwargs["filter"] = filters
        pairs = self.store.similarity_search_with_score(query, **search_kwargs)
        candidates: list[RetrievalCandidate] = []
        trace_candidates: list[RetrievalTraceCandidate] = []
        filter_reasons: dict[str, int] = {}

        for rank, (document, raw_score) in enumerate(pairs, start=1):
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                score = None

            chunk = ChunkRecord.from_document(
                document.page_content,
                dict(document.metadata),
                fallback_rank=rank - 1,
            )
            reason = score_filter_reason(score, threshold, self.score_direction)
            accepted = reason is None
            if accepted:
                candidates.append(
                    RetrievalCandidate(
                        chunk=chunk,
                        retriever="dense",
                        rank=rank,
                        raw_score=score,
                        score_metric=self.score_metric,
                        score_direction=self.score_direction,
                        dense_rank=rank,
                    )
                )
            else:
                filter_reasons[reason] = filter_reasons.get(reason, 0) + 1

            trace_candidates.append(
                RetrievalTraceCandidate(
                    chunk_id=chunk.chunk_id,
                    rank=rank,
                    raw_score=(
                        score if score is not None and math.isfinite(score) else None
                    ),
                    accepted=accepted,
                    filter_reason=reason,
                )
            )

        elapsed_ms = (perf_counter() - started) * 1000
        trace = build_retrieval_trace(
            query=query,
            candidate_count=len(pairs),
            returned_count=len(candidates),
            elapsed_ms=elapsed_ms,
            candidates=trace_candidates,
            filter_reasons=filter_reasons,
            parameters={
                "top_k": top_k,
                "min_score": threshold,
                "score_metric": self.score_metric,
                "score_direction": self.score_direction,
                "filters": filters or {},
            },
        )
        return RetrievalResult(candidates=tuple(candidates), trace=trace)


# Backward-compatible name used by existing scripts/tests during the migration.
KnowledgeRetriever = FaissDenseRetriever
