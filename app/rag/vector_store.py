"""Backend-neutral vector data management for FAISS and Milvus.

VectorStore is the write/query primitive. DenseRetriever remains the RAG-facing
policy layer that adds query embedding, score filtering, and RetrievalTrace.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from app.config import settings
from app.rag.contracts import VectorRecord, VectorSearchHit


@runtime_checkable
class VectorStore(Protocol):
    """Storage contract shared by local FAISS and service-based Milvus."""

    metric_type: str
    score_direction: str

    def reset(self) -> None: ...
    def add(self, records: Sequence[VectorRecord]) -> None: ...
    def update(self, records: Sequence[VectorRecord]) -> None: ...
    def delete(self, ids: Sequence[str]) -> None: ...
    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
    ) -> list[VectorSearchHit]: ...
    def close(self) -> None: ...


def _validate_batch(records: Sequence[VectorRecord], dimension: int) -> None:
    if not records:
        raise ValueError("records 不能为空")
    ids = [record.id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("同一批 records 中不能包含重复 id")
    for record in records:
        if len(record.embedding) != dimension:
            raise ValueError(
                f"向量维度不匹配：record={record.id}, "
                f"expected={dimension}, actual={len(record.embedding)}"
            )


_FILTER_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MILVUS_SCALAR_FIELDS = {
    "chunk_id", "document_id", "document_version_id", "source",
    "chunk_index", "page", "section_path", "parent_chunk_id",
    "root_chunk_id", "chunk_level", "content_hash",
}


def _matches_filters(
    payload: Mapping[str, Any], filters: Mapping[str, Any] | None
) -> bool:
    """Apply shared exact-match / any-of filter semantics to a payload."""
    if not filters:
        return True
    for key, expected in filters.items():
        actual = payload.get(key)
        if isinstance(expected, (list, tuple, set)):
            if not expected:
                raise ValueError(f"过滤条件 {key!r} 的候选值不能为空")
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _milvus_literal(value: Any) -> str:
    """Serialize one safe scalar value for a Milvus filter expression."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and math.isfinite(value):
        return repr(value)
    raise ValueError(
        "Filter 仅支持字符串、整数、有限浮点数、布尔值或这些类型组成的列表"
    )


def _build_milvus_filter_expr(filters: Mapping[str, Any] | None) -> str:
    """Compile backend-neutral filters into a Milvus scalar/JSON expression."""
    if not filters:
        return ""
    expressions: list[str] = []
    for key, expected in filters.items():
        if not isinstance(key, str) or not _FILTER_KEY_PATTERN.fullmatch(key):
            raise ValueError(f"非法的 metadata filter 字段名：{key!r}")
        field = (
            key
            if key in _MILVUS_SCALAR_FIELDS
            else f"metadata[{json.dumps(key)}]"
        )
        if isinstance(expected, (list, tuple, set)):
            values = list(expected)
            if not values:
                raise ValueError(f"过滤条件 {key!r} 的候选值不能为空")
            if isinstance(expected, set):
                values.sort(key=lambda item: (type(item).__name__, repr(item)))
            literals = ", ".join(_milvus_literal(value) for value in values)
            expressions.append(f"{field} in [{literals}]")
        else:
            expressions.append(f"{field} == {_milvus_literal(expected)}")
    return " and ".join(expressions)


# ---------------------------------------------------------------------------
# Local FAISS backend
# ---------------------------------------------------------------------------


class FaissVectorStore:
    """Persistent FAISS IndexIDMap2 store; deletion uses stable external IDs."""

    metric_type = "IP"
    score_direction = "higher_is_better"

    def __init__(self, dimension: int, index_dir: str | Path):
        if dimension <= 0:
            raise ValueError("dimension 必须大于 0")
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("FAISS 后端需要安装 faiss-cpu") from exc

        self._faiss = faiss
        self._np = np
        self.dimension = dimension
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.index_dir / "vectors.faiss"
        self._metadata_path = self.index_dir / "records.json"
        self._id_to_int: dict[str, int] = {}
        self._int_to_record: dict[int, dict[str, Any]] = {}
        self._next_id = 1

        if self._index_path.exists() and self._metadata_path.exists():
            self._index = faiss.read_index(str(self._index_path))
            if self._index.d != dimension:
                raise ValueError(
                    f"FAISS 索引维度不匹配：expected={dimension}, "
                    f"actual={self._index.d}"
                )
            saved = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            self._id_to_int = {
                str(key): int(value) for key, value in saved["id_to_int"].items()
            }
            self._int_to_record = {
                int(key): value for key, value in saved["records"].items()
            }
            self._next_id = int(saved["next_id"])
        else:
            self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))

    def reset(self) -> None:
        self._index = self._faiss.IndexIDMap2(self._faiss.IndexFlatIP(self.dimension))
        self._id_to_int.clear()
        self._int_to_record.clear()
        self._next_id = 1
        self._persist()

    def add(self, records: Sequence[VectorRecord]) -> None:
        _validate_batch(records, self.dimension)
        duplicates = [record.id for record in records if record.id in self._id_to_int]
        if duplicates:
            raise ValueError(f"向量 ID 已存在：{duplicates[:3]}")
        self._insert(records)
        self._persist()

    def update(self, records: Sequence[VectorRecord]) -> None:
        _validate_batch(records, self.dimension)
        self.delete([record.id for record in records], _persist=False)
        self._insert(records)
        self._persist()

    def _insert(self, records: Sequence[VectorRecord]) -> None:
        vectors = self._np.asarray(
            [record.embedding for record in records], dtype="float32"
        )
        internal_ids = []
        for record in records:
            internal_id = self._next_id
            self._next_id += 1
            self._id_to_int[record.id] = internal_id
            self._int_to_record[internal_id] = {
                "id": record.id,
                "payload": record.payload,
            }
            internal_ids.append(internal_id)
        self._index.add_with_ids(
            vectors, self._np.asarray(internal_ids, dtype="int64")
        )

    def delete(self, ids: Sequence[str], *, _persist: bool = True) -> None:
        internal_ids = [
            self._id_to_int.pop(record_id)
            for record_id in ids
            if record_id in self._id_to_int
        ]
        if internal_ids:
            self._index.remove_ids(self._np.asarray(internal_ids, dtype="int64"))
            for internal_id in internal_ids:
                self._int_to_record.pop(internal_id, None)
            if _persist:
                self._persist()

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
    ) -> list[VectorSearchHit]:
        if top_k <= 0:
            raise ValueError("top_k 必须是正整数")
        if len(query_vector) != self.dimension:
            raise ValueError("query_vector 维度与索引不匹配")
        if self._index.ntotal == 0:
            return []
        query = self._np.asarray(query_vector, dtype="float32")

        if filters:
            # FAISS has no native metadata predicate: filter local payloads
            # first, then score only eligible vectors (IndexFlatIP is exact).
            eligible = [
                (internal_id, item)
                for internal_id, item in self._int_to_record.items()
                if _matches_filters(
                    {**item["payload"], "chunk_id": item["id"]}, filters
                )
            ]
            if not eligible:
                return []
            vectors = self._np.asarray(
                [self._index.reconstruct(internal_id) for internal_id, _ in eligible],
                dtype="float32",
            )
            scores = vectors @ query
            ranked = sorted(
                zip(scores.tolist(), eligible, strict=True),
                key=lambda pair: pair[0],
                reverse=True,
            )[:top_k]
            return [
                VectorSearchHit(
                    id=item["id"],
                    score=float(score),
                    payload=item["payload"],
                    score_metric=self.metric_type,
                    score_direction=self.score_direction,
                )
                for score, (_, item) in ranked
            ]

        scores, ids = self._index.search(
            query.reshape(1, -1), min(top_k, self._index.ntotal)
        )
        hits = []
        for score, internal_id in zip(scores[0], ids[0], strict=True):
            if internal_id == -1:
                continue
            item = self._int_to_record.get(int(internal_id))
            if item is not None:
                hits.append(
                    VectorSearchHit(
                        id=item["id"],
                        score=float(score),
                        payload=item["payload"],
                        score_metric=self.metric_type,
                        score_direction=self.score_direction,
                    )
                )
        return hits

    def _persist(self) -> None:
        self._faiss.write_index(self._index, str(self._index_path))
        state = {
            "id_to_int": self._id_to_int,
            "records": self._int_to_record,
            "next_id": self._next_id,
        }
        temporary = self._metadata_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(state, ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(self._metadata_path)

    def close(self) -> None:
        self._persist()


# ---------------------------------------------------------------------------
# Milvus backend
# ---------------------------------------------------------------------------


class MilvusVectorStore:
    """Milvus CRUD adapter with optional native BM25 full-text retrieval."""

    def __init__(
        self,
        *,
        uri: str = "http://localhost:19530",
        collection_name: str = "knowledge_chunks",
        dimension: int,
        client: Any | None = None,
        metric_type: str = "IP",
        index_type: str = "FLAT",
        index_build_params: Mapping[str, Any] | None = None,
        search_params: Mapping[str, Any] | None = None,
        enable_bm25: bool = False,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        create_if_missing: bool = True,
        load_collection: bool = True,
    ):
        if dimension <= 0:
            raise ValueError("dimension 必须大于 0")
        metric = metric_type.upper()
        if metric not in {"IP", "COSINE", "L2"}:
            raise ValueError("metric_type 仅支持 IP、COSINE、L2")
        self.dimension = dimension
        self.collection_name = collection_name
        self.enable_bm25 = enable_bm25
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        if not math.isfinite(self.bm25_k1) or not 1.2 <= self.bm25_k1 <= 2.0:
            raise ValueError("bm25_k1 必须在 Milvus 推荐范围 [1.2, 2.0] 内")
        if not math.isfinite(self.bm25_b) or not 0 <= self.bm25_b <= 1:
            raise ValueError("bm25_b 必须在 [0, 1] 范围内")
        selected_index = index_type.upper()
        if selected_index not in {"FLAT", "IVF_FLAT", "HNSW"}:
            raise ValueError("index_type 仅支持 FLAT、IVF_FLAT、HNSW")
        self.index_type = selected_index
        self.index_build_params = dict(index_build_params or {})
        self.search_params = dict(search_params or {})
        self._validate_index_params()
        self.metric_type = metric
        self.score_direction = (
            "lower_is_better" if metric == "L2" else "higher_is_better"
        )
        if client is None:
            try:
                from pymilvus import MilvusClient
            except ImportError as exc:
                raise RuntimeError(
                    "Milvus 后端需要安装可选依赖：uv sync --extra milvus"
                ) from exc
            client = MilvusClient(uri=uri)
        self.client = client

        if not self.client.has_collection(collection_name):
            if not create_if_missing:
                raise RuntimeError(f"Milvus Collection 不存在：{collection_name}")
            self._create_collection()
        else:
            self._validate_existing_collection()
        if load_collection:
            self.client.load_collection(collection_name=collection_name)

    def _validate_index_params(self) -> None:
        """Validate index-specific build and search options before connecting."""
        if self.index_type == "FLAT":
            if self.index_build_params or self.search_params:
                raise ValueError("FLAT 不需要 index_build_params 或 search_params")
            return
        if self.index_type == "IVF_FLAT":
            nlist = self.index_build_params.get("nlist")
            nprobe = self.search_params.get("nprobe")
            if not isinstance(nlist, int) or nlist <= 0:
                raise ValueError("IVF_FLAT 的 index_build_params 必须包含正整数 nlist")
            if not isinstance(nprobe, int) or not 1 <= nprobe <= nlist:
                raise ValueError("IVF_FLAT 的 search_params.nprobe 必须在 [1, nlist] 范围内")
            return
        m = self.index_build_params.get("M")
        ef_construction = self.index_build_params.get("efConstruction")
        ef = self.search_params.get("ef")
        if not isinstance(m, int) or m <= 0:
            raise ValueError("HNSW 的 index_build_params 必须包含正整数 M")
        if not isinstance(ef_construction, int) or ef_construction <= 0:
            raise ValueError("HNSW 的 index_build_params 必须包含正整数 efConstruction")
        if not isinstance(ef, int) or ef <= 0:
            raise ValueError("HNSW 的 search_params 必须包含正整数 ef")

    def _validate_existing_collection(self) -> None:
        """Fail early when an existing Collection has an incompatible vector dimension."""
        describe = getattr(self.client, "describe_collection", None)
        if not callable(describe):
            return
        description = describe(collection_name=self.collection_name)

        # MilvusClient.describe_collection() returns fields at the top level.
        # Some wrappers expose the same schema nested under schema.fields.
        fields = description.get("fields") or (
            (description.get("schema") or {}).get("fields") or []
        )
        # If a wrapper does not expose field details, avoid a false negative.
        if not fields:
            return

        vector_field = next(
            (field for field in fields if field.get("name") == "embedding"),
            None,
        )
        if vector_field is None:
            raise RuntimeError(
                f"Milvus Collection 缺少 embedding 字段：{self.collection_name}"
            )
        params = vector_field.get("params") or {}
        actual_dimension = params.get("dim", vector_field.get("dim"))
        if actual_dimension is not None and int(actual_dimension) != self.dimension:
            raise ValueError(
                "Milvus Collection 向量维度不匹配："
                f"collection={actual_dimension}, model={self.dimension}。"
                "请使用新的 Collection，或确认 Embedding 模型版本。"
            )
        if self.enable_bm25 and not any(
            field.get("name") == "sparse_embedding" for field in fields
        ):
            raise RuntimeError(
                f"Milvus Collection 缺少 sparse_embedding 字段：{self.collection_name}。"
                "请使用独立 Sparse Collection 并重新构建。"
            )

    def _create_collection(self) -> None:
        from pymilvus import DataType
        if self.enable_bm25:
            from pymilvus import Function, FunctionType

        schema = self.client.create_schema(
            auto_id=False, enable_dynamic_field=False
        )
        # Keep the schema compatible with MilvusDenseRetriever's existing
        # Collection contract. VectorRecord.id maps to the stable chunk_id.
        schema.add_field(
            field_name="chunk_id",
            datatype=DataType.VARCHAR,
            is_primary=True,
            max_length=512,
        )
        schema.add_field(
            field_name="document_id", datatype=DataType.VARCHAR, max_length=256
        )
        schema.add_field(
            field_name="document_version_id",
            datatype=DataType.VARCHAR,
            max_length=256,
        )
        content_options = (
            {"enable_analyzer": True, "analyzer_params": {"type": "chinese"}}
            if self.enable_bm25 else {}
        )
        schema.add_field(
            field_name="content", datatype=DataType.VARCHAR,
            max_length=65535, **content_options
        )
        schema.add_field(
            field_name="source", datatype=DataType.VARCHAR, max_length=4096
        )
        schema.add_field(field_name="chunk_index", datatype=DataType.INT64)
        schema.add_field(
            field_name="page", datatype=DataType.INT64, nullable=True
        )
        schema.add_field(
            field_name="section_path",
            datatype=DataType.VARCHAR,
            max_length=4096,
            nullable=True,
        )
        schema.add_field(
            field_name="parent_chunk_id",
            datatype=DataType.VARCHAR,
            max_length=512,
            nullable=True,
        )
        schema.add_field(
            field_name="root_chunk_id",
            datatype=DataType.VARCHAR,
            max_length=512,
            nullable=True,
        )
        schema.add_field(field_name="chunk_level", datatype=DataType.INT64)
        schema.add_field(
            field_name="content_hash", datatype=DataType.VARCHAR, max_length=64
        )
        schema.add_field(field_name="metadata", datatype=DataType.JSON)
        schema.add_field(
            field_name="embedding",
            datatype=DataType.FLOAT_VECTOR,
            dim=self.dimension,
        )
        if self.enable_bm25:
            schema.add_field(
                field_name="sparse_embedding",
                datatype=DataType.SPARSE_FLOAT_VECTOR,
            )
            schema.add_function(
                Function(
                    name="content_bm25",
                    input_field_names=["content"],
                    output_field_names=["sparse_embedding"],
                    function_type=FunctionType.BM25,
                )
            )
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type=self.index_type,
            metric_type=self.metric_type,
            params=self.index_build_params,
        )
        if self.enable_bm25:
            index_params.add_index(
                field_name="sparse_embedding",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
                params={
                    "inverted_index_algo": "DAAT_MAXSCORE",
                    "bm25_k1": self.bm25_k1,
                    "bm25_b": self.bm25_b,
                },
            )
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )

    def reset(self) -> None:
        # A full rebuild must remove records for deleted source files too.
        self.client.delete(
            collection_name=self.collection_name, filter='chunk_id != ""'
        )
        self.flush()

    def flush(self) -> None:
        """Flush pending mutations so newly indexed vectors are queryable."""
        flush = getattr(self.client, "flush", None)
        if callable(flush):
            flush(collection_name=self.collection_name)

    def add(self, records: Sequence[VectorRecord]) -> None:
        _validate_batch(records, self.dimension)
        rows = [self._to_milvus_row(record) for record in records]
        self.client.insert(collection_name=self.collection_name, data=rows)

    def update(self, records: Sequence[VectorRecord]) -> None:
        _validate_batch(records, self.dimension)
        rows = [self._to_milvus_row(record) for record in records]
        self.client.upsert(collection_name=self.collection_name, data=rows)

    def delete(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        expression = (
            "chunk_id in [" + ", ".join(json.dumps(item) for item in ids) + "]"
        )
        self.client.delete(
            collection_name=self.collection_name, filter=expression
        )

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
    ) -> list[VectorSearchHit]:
        if top_k <= 0:
            raise ValueError("top_k 必须是正整数")
        if len(query_vector) != self.dimension:
            raise ValueError("query_vector 维度与 Collection 不匹配")
        filter_expr = _build_milvus_filter_expr(filters)
        runtime_search_params = dict(self.search_params)
        if self.index_type == "HNSW":
            # Milvus requires HNSW ef >= limit for a regular KNN search.
            runtime_search_params["ef"] = max(
                int(runtime_search_params["ef"]), top_k
            )
        search_kwargs = dict(
            collection_name=self.collection_name,
            data=[list(query_vector)],
            anns_field="embedding",
            search_params={
                "metric_type": self.metric_type,
                "params": runtime_search_params,
            },
            limit=top_k,
            output_fields=[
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
            ],
        )
        if filter_expr:
            search_kwargs["filter"] = filter_expr
        response = self.client.search(**search_kwargs)
        hits = response[0] if response else []
        results = []
        for hit in hits:
            entity = dict(hit.get("entity") or {})
            payload = dict(entity.get("metadata") or {})
            payload.update(
                {key: value for key, value in entity.items() if key != "metadata"}
            )
            results.append(
                VectorSearchHit(
                    id=str(entity.get("chunk_id") or hit["id"]),
                    score=float(hit["distance"]),
                    payload=payload,
                    score_metric=self.metric_type,
                    score_direction=self.score_direction,
                )
            )
        return results

    def search_sparse(
        self, query_text: str, *, top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
    ) -> list[VectorSearchHit]:
        """Search BM25 with raw text; Milvus applies the field Analyzer."""
        if not self.enable_bm25:
            raise RuntimeError("当前 Milvus Collection 未启用 BM25")
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query_text 不能为空，且必须是字符串")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k 必须是正整数")
        kwargs = {
            "collection_name": self.collection_name,
            "data": [query_text],
            "anns_field": "sparse_embedding",
            "search_params": {"metric_type": "BM25", "params": {}},
            "limit": top_k,
            "output_fields": [
                "chunk_id", "document_id", "document_version_id", "content",
                "source", "chunk_index", "page", "section_path",
                "parent_chunk_id", "root_chunk_id", "chunk_level",
                "content_hash", "metadata",
            ],
        }
        expr = _build_milvus_filter_expr(filters)
        if expr:
            kwargs["filter"] = expr
        response = self.client.search(**kwargs)
        hits = response[0] if response else []
        results = []
        for hit in hits:
            entity = dict(hit.get("entity") or {})
            payload = dict(entity.get("metadata") or {})
            payload.update({k: v for k, v in entity.items() if k != "metadata"})
            results.append(VectorSearchHit(
                id=str(entity.get("chunk_id") or hit["id"]),
                score=float(hit["distance"]), payload=payload,
                score_metric="BM25", score_direction="higher_is_better",
            ))
        return results

    @staticmethod
    def _to_milvus_row(record: VectorRecord) -> dict[str, Any]:
        payload = record.payload
        return {
            "chunk_id": record.id,
            "document_id": str(payload.get("document_id") or "unknown"),
            "document_version_id": str(
                payload.get("document_version_id") or "unknown"
            ),
            "content": str(payload.get("content") or ""),
            "source": str(payload.get("source") or "unknown"),
            "chunk_index": int(payload.get("chunk_index") or 0),
            "page": payload.get("page"),
            "section_path": payload.get("section_path"),
            "parent_chunk_id": payload.get("parent_chunk_id"),
            "root_chunk_id": payload.get("root_chunk_id"),
            "chunk_level": int(payload.get("chunk_level") or 1),
            "content_hash": str(payload.get("content_hash") or ""),
            "metadata": payload,
            "embedding": record.embedding,
        }

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------


def create_vector_store(
    *,
    dimension: int,
    backend: str | None = None,
    collection_name: str | None = None,
    enable_bm25: bool = False,
) -> VectorStore:
    """Create a VectorStore for the configured FAISS or Milvus backend.

    The caller owns the returned instance and must call close() at shutdown.
    """
    selected = (backend or settings.vector_store_backend).lower()
    print(f"[RAG] 当前使用的向量数据库: {selected}")
    if enable_bm25 and selected != "milvus":
        raise ValueError("Milvus 原生 BM25 仅支持 backend=milvus")
    if selected == "faiss":
        return FaissVectorStore(
            dimension=dimension,
            index_dir=settings.faiss_index_dir,
        )
    if selected == "milvus":
        index_type = settings.milvus_index_type.upper()
        if index_type == "FLAT":
            index_build_params = {}
            search_params = {}
        elif index_type == "IVF_FLAT":
            index_build_params = {"nlist": settings.milvus_ivf_nlist}
            search_params = {"nprobe": settings.milvus_ivf_nprobe}
        elif index_type == "HNSW":
            index_build_params = {
                "M": settings.milvus_hnsw_m,
                "efConstruction": settings.milvus_hnsw_ef_construction,
            }
            search_params = {"ef": settings.milvus_hnsw_ef}
        else:
            raise ValueError(
                "MILVUS_INDEX_TYPE 仅支持 FLAT、IVF_FLAT、HNSW"
            )
        return MilvusVectorStore(
            uri=settings.milvus_uri,
            collection_name=collection_name or settings.milvus_collection_name,
            dimension=dimension,
            enable_bm25=enable_bm25,
            bm25_k1=settings.milvus_bm25_k1,
            bm25_b=settings.milvus_bm25_b,
            metric_type=settings.milvus_metric_type,
            index_type=index_type,
            index_build_params=index_build_params,
            search_params=search_params,
        )
    raise ValueError(f"不支持的向量存储后端：{selected}")
