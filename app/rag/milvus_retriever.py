"""Milvus implementation of the backend-neutral DenseRetriever contract."""

from __future__ import annotations

import json
import math
from time import perf_counter
from typing import Any

from app.knowledge.embeddings import EmbeddingModel
from app.rag.contracts import (
    ChunkRecord,
    RetrievalCandidate,
    RetrievalResult,
    RetrievalTraceCandidate,
)
from app.rag.exceptions import VectorSearchError, VectorStoreUnavailableError
from app.rag.retrieval_utils import score_filter_reason, validate_min_score
from app.rag.tracing import build_retrieval_trace


_FILTERABLE_FIELDS = {
    "chunk_id",
    "document_id",
    "document_version_id",
    "source",
    "page",
    "chunk_index",
    "section_path",
    "chunk_level",
}
_OUTPUT_FIELDS = [
    "chunk_id",
    "document_id",
    "document_version_id",
    "content",
    "source",
    "chunk_index",
    "page",
    "section_path",
    "parent_chunk_id",
    "root_chunk_id",
    "chunk_level",
    "content_hash",
    "metadata",
]


class MilvusDenseRetriever:
    """Dense retriever using MilvusClient and the project's BGE query encoder.

    The Collection is expected to expose the fields in _OUTPUT_FIELDS and a
    FLOAT_VECTOR field named 'embedding'. Collection creation/ingestion belongs
    to the indexing layer, not this query adapter.
    """

    def __init__(
        self,
        uri: str = "http://localhost:19530",
        collection_name: str = "knowledge_chunks",
        *,
        client: Any | None = None,
        embedding_model: EmbeddingModel | None = None,
        metric_type: str = "IP",
        search_params: dict[str, Any] | None = None,
        vector_field: str = "embedding",
        load_collection: bool = True,
    ):
        metric = metric_type.upper()
        if metric not in {"IP", "COSINE", "L2"}:
            raise ValueError("metric_type 仅支持 IP、COSINE、L2")
        self.collection_name = collection_name
        self.metric_type = metric
        self.score_direction = (
            "lower_is_better" if metric == "L2" else "higher_is_better"
        )
        self.vector_field = vector_field
        self.embedding_model = embedding_model or EmbeddingModel()
        self.search_params = {"ef": 64} if search_params is None else search_params

        if client is None:
            try:
                from pymilvus import MilvusClient
            except ImportError as exc:
                raise RuntimeError(
                    "使用 Milvus 后端需要安装可选依赖：uv sync --extra milvus"
                ) from exc
            try:
                client = MilvusClient(uri=uri)
            except Exception as exc:
                raise VectorStoreUnavailableError(
                    "无法创建 Milvus Client"
                ) from exc
        self.client = client

        if load_collection:
            try:
                self.client.load_collection(collection_name=self.collection_name)
            except Exception as exc:
                raise VectorStoreUnavailableError(
                    f"Milvus Collection 加载失败：{self.collection_name}"
                ) from exc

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
        filter_expression = build_filter_expression(filters)

        encoded_query = self.embedding_model.encode_query(query)[0]
        # EmbeddingModel normally returns a NumPy array, while lightweight
        # adapters/tests may return a plain list or another sequence.
        query_vector = (
            encoded_query.tolist()
            if callable(getattr(encoded_query, "tolist", None))
            else list(encoded_query)
        )
        started = perf_counter()
        try:
            response = self.client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                anns_field=self.vector_field,
                search_params={
                    "metric_type": self.metric_type,
                    "params": self.search_params,
                },
                limit=top_k,
                filter=filter_expression,
                output_fields=_OUTPUT_FIELDS,
            )
        except Exception as exc:
            raise VectorSearchError(
                f"Milvus 向量检索失败：{self.collection_name}"
            ) from exc

        hits = response[0] if response else []
        candidates: list[RetrievalCandidate] = []
        trace_candidates: list[RetrievalTraceCandidate] = []
        filter_reasons: dict[str, int] = {}

        for rank, hit in enumerate(hits, start=1):
            entity = dict(hit.get("entity") or {})
            raw_id = hit.get("id")
            metadata = dict(entity.get("metadata") or {})
            metadata.update(
                {key: value for key, value in entity.items() if key != "metadata"}
            )
            metadata.setdefault("chunk_id", str(raw_id))
            content = str(entity.get("content") or "")
            chunk = ChunkRecord.from_document(
                content,
                metadata,
                fallback_rank=rank - 1,
            )
            try:
                score = float(hit.get("distance"))
            except (TypeError, ValueError):
                score = None

            reason = score_filter_reason(score, threshold, self.score_direction)
            accepted = reason is None
            if accepted:
                candidates.append(
                    RetrievalCandidate(
                        chunk=chunk,
                        retriever="dense",
                        rank=rank,
                        raw_score=score,
                        score_metric=self.metric_type,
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
            candidate_count=len(hits),
            returned_count=len(candidates),
            elapsed_ms=elapsed_ms,
            candidates=trace_candidates,
            filter_reasons=filter_reasons,
            parameters={
                "top_k": top_k,
                "min_score": threshold,
                "score_metric": self.metric_type,
                "score_direction": self.score_direction,
                "filters": filters or {},
            },
        )
        return RetrievalResult(candidates=tuple(candidates), trace=trace)

    def close(self) -> None:
        """Release the underlying Milvus client when the application shuts down."""
        close = getattr(self.client, "close", None)
        if callable(close):
            close()


def build_filter_expression(filters: dict | None) -> str:
    """Build a restricted Milvus expression from equality / membership filters."""
    if filters is None:
        return ""
    if not isinstance(filters, dict):
        raise ValueError("filters 必须是 dict")
    if not filters:
        return ""

    expressions = []
    for field, value in filters.items():
        if field not in _FILTERABLE_FIELDS:
            raise ValueError(f"不支持对字段进行过滤：{field}")
        if isinstance(value, (list, tuple, set)):
            if not value:
                expressions.append("false")
                continue
            rendered = ", ".join(_literal(item) for item in value)
            expressions.append(f"{field} in [{rendered}]")
        else:
            expressions.append(f"{field} == {_literal(value)}")
    return " and ".join(expressions)


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise ValueError("过滤条件数值必须是有限值")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise ValueError(f"不支持的过滤值类型：{type(value).__name__}")
