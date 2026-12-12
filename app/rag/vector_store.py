"""Backend-neutral vector data management for FAISS and Milvus.

VectorStore is the write/query primitive. DenseRetriever remains the RAG-facing
policy layer that adds query embedding, score filtering, and RetrievalTrace.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator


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


@runtime_checkable
class VectorStore(Protocol):
    """Storage contract shared by local FAISS and service-based Milvus."""

    def add(self, records: Sequence[VectorRecord]) -> None: ...
    def update(self, records: Sequence[VectorRecord]) -> None: ...
    def delete(self, ids: Sequence[str]) -> None: ...
    def search(
        self, query_vector: Sequence[float], *, top_k: int = 5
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


class FaissVectorStore:
    """Persistent FAISS IndexIDMap2 store; deletion uses stable external IDs."""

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
        self, query_vector: Sequence[float], *, top_k: int = 5
    ) -> list[VectorSearchHit]:
        if top_k <= 0:
            raise ValueError("top_k 必须是正整数")
        if len(query_vector) != self.dimension:
            raise ValueError("query_vector 维度与索引不匹配")
        if self._index.ntotal == 0:
            return []
        query = self._np.asarray([query_vector], dtype="float32")
        scores, ids = self._index.search(query, min(top_k, self._index.ntotal))
        hits = []
        for score, internal_id in zip(scores[0], ids[0], strict=True):
            if internal_id == -1:
                continue
            item = self._int_to_record.get(int(internal_id))
            if item is not None:
                hits.append(
                    VectorSearchHit(
                        id=item["id"], score=float(score), payload=item["payload"]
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


class MilvusVectorStore:
    """Milvus CRUD adapter using a stable VARCHAR primary key and JSON payload."""

    def __init__(
        self,
        *,
        uri: str = "http://localhost:19530",
        collection_name: str = "knowledge_chunks",
        dimension: int,
        client: Any | None = None,
        metric_type: str = "IP",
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
        self.metric_type = metric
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
        if load_collection:
            self.client.load_collection(collection_name=collection_name)

    def _create_collection(self) -> None:
        from pymilvus import DataType

        schema = self.client.create_schema(
            auto_id=False, enable_dynamic_field=False
        )
        schema.add_field(
            field_name="id", datatype=DataType.VARCHAR, is_primary=True,
            max_length=256,
        )
        schema.add_field(
            field_name="embedding", datatype=DataType.FLOAT_VECTOR,
            dim=self.dimension,
        )
        schema.add_field(field_name="payload", datatype=DataType.JSON)
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="AUTOINDEX",
            metric_type=self.metric_type,
        )
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )

    def add(self, records: Sequence[VectorRecord]) -> None:
        _validate_batch(records, self.dimension)
        rows = [
            {"id": record.id, "embedding": record.embedding, "payload": record.payload}
            for record in records
        ]
        self.client.insert(collection_name=self.collection_name, data=rows)

    def update(self, records: Sequence[VectorRecord]) -> None:
        _validate_batch(records, self.dimension)
        rows = [
            {"id": record.id, "embedding": record.embedding, "payload": record.payload}
            for record in records
        ]
        self.client.upsert(collection_name=self.collection_name, data=rows)

    def delete(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        expression = "id in [" + ", ".join(json.dumps(item) for item in ids) + "]"
        self.client.delete(
            collection_name=self.collection_name, filter=expression
        )

    def search(
        self, query_vector: Sequence[float], *, top_k: int = 5
    ) -> list[VectorSearchHit]:
        if top_k <= 0:
            raise ValueError("top_k 必须是正整数")
        if len(query_vector) != self.dimension:
            raise ValueError("query_vector 维度与 Collection 不匹配")
        response = self.client.search(
            collection_name=self.collection_name,
            data=[list(query_vector)],
            anns_field="embedding",
            search_params={"metric_type": self.metric_type, "params": {}},
            limit=top_k,
            output_fields=["payload"],
        )
        hits = response[0] if response else []
        return [
            VectorSearchHit(
                id=str(hit["id"]),
                score=float(hit["distance"]),
                payload=dict((hit.get("entity") or {}).get("payload") or {}),
            )
            for hit in hits
        ]

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()
