"""Storage contract for hierarchical parent chunks.

Only L1/L2 nodes belong in ParentStore. Retrieval leaves (L3) remain in
VectorStore/Milvus and point back to their parent IDs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from app.config import settings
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


_TABLE_NAME = "parent_chunks"
_COLUMNS = (
    "chunk_id",
    "document_id",
    "document_version_id",
    "chunk_level",
    "parent_chunk_id",
    "root_chunk_id",
    "content",
    "source",
    "chunk_index",
    "content_hash",
    "chunker_version",
    "page",
    "section_path",
    "tenant_id",
    "user_id",
    "owner_id",
    "knowledge_base_id",
    "acl_tags",
    "metadata",
)
_FILTER_COLUMNS = {
    "document_id": "document_id",
    "document_version_id": "document_version_id",
    "chunk_level": "chunk_level",
    "parent_chunk_id": "parent_chunk_id",
    "root_chunk_id": "root_chunk_id",
    "source": "source",
    "tenant_id": "tenant_id",
    "user_id": "user_id",
    "owner_id": "owner_id",
    "knowledge_base_id": "knowledge_base_id",
    "acl_tags": "acl_tags",
}


class PostgresParentStore:
    """Persist L1/L2 ChunkNode records in PostgreSQL.

    A connection pool is owned by this object unless a pool is injected
    (primarily useful for tests). Schema creation is idempotent.
    """

    def __init__(
        self,
        dsn: str,
        *,
        pool: Any | None = None,
        initialize_schema: bool = True,
    ) -> None:
        if not dsn and pool is None:
            raise ValueError("PostgreSQL DSN 不能为空")
        self._owns_pool = pool is None
        if pool is None:
            try:
                from psycopg.rows import dict_row
                from psycopg_pool import ConnectionPool
            except ImportError as exc:
                raise RuntimeError(
                    "PostgreSQL ParentStore 需要安装可选依赖：uv sync --extra postgres"
                ) from exc
            self._pool = ConnectionPool(
                conninfo=dsn,
                min_size=1,
                max_size=5,
                kwargs={"row_factory": dict_row},
                open=True,
            )
        else:
            self._pool = pool

        if initialize_schema:
            self.ensure_schema()

    def ensure_schema(self) -> None:
        """Create the parent table and lookup indexes if they do not exist."""
        statements = (
            """
            CREATE TABLE IF NOT EXISTS parent_chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                document_version_id TEXT NOT NULL,
                chunk_level SMALLINT NOT NULL CHECK (chunk_level IN (1, 2)),
                parent_chunk_id TEXT REFERENCES parent_chunks(chunk_id)
                    ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED,
                root_chunk_id TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
                content_hash TEXT NOT NULL,
                chunker_version TEXT NOT NULL,
                page INTEGER CHECK (page IS NULL OR page >= 1),
                section_path TEXT,
                tenant_id TEXT,
                user_id TEXT,
                owner_id TEXT,
                knowledge_base_id TEXT,
                acl_tags TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
                metadata JSONB NOT NULL DEFAULT '{}'::JSONB,
                CHECK (
                    (chunk_level = 1 AND parent_chunk_id IS NULL AND root_chunk_id = chunk_id)
                    OR
                    (chunk_level = 2 AND parent_chunk_id IS NOT NULL
                        AND parent_chunk_id = root_chunk_id AND root_chunk_id <> chunk_id)
                )
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_parent_chunks_version
            ON parent_chunks (document_version_id)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_parent_chunks_parent
            ON parent_chunks (parent_chunk_id)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_parent_chunks_scope
            ON parent_chunks (tenant_id, knowledge_base_id, document_version_id)
            """,
        )
        with self._pool.connection() as connection, connection.cursor() as cursor:
            for statement in statements:
                cursor.execute(statement)

    @staticmethod
    def _validate_parent_nodes(nodes: Sequence[ChunkNode]) -> None:
        if not nodes:
            raise ValueError("nodes 不能为空")
        ids = [node.chunk_id for node in nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("同一批 nodes 中不能包含重复 chunk_id")
        invalid = [node.chunk_id for node in nodes if node.chunk_level == 3]
        if invalid:
            raise ValueError(
                "ParentStore 只接受 L1/L2，不能写入 L3 Leaf：" + ", ".join(invalid[:3])
            )

    @staticmethod
    def _to_row(node: ChunkNode) -> tuple[Any, ...]:
        return (
            node.chunk_id,
            node.document_id,
            node.document_version_id,
            node.chunk_level,
            node.parent_chunk_id,
            node.root_chunk_id,
            node.content,
            node.source,
            node.chunk_index,
            node.content_hash,
            node.chunker_version,
            node.page,
            node.section_path,
            node.tenant_id,
            node.user_id,
            node.owner_id,
            node.knowledge_base_id,
            list(node.acl_tags),
            json.dumps(node.metadata, ensure_ascii=False),
        )

    def upsert(self, nodes: Sequence[ChunkNode]) -> None:
        """Atomically insert/update L1/L2 records using stable chunk IDs."""
        self._validate_parent_nodes(nodes)
        columns = ", ".join(_COLUMNS)
        placeholders = ", ".join(
            "%s::jsonb" if column == "metadata" else "%s" for column in _COLUMNS
        )
        updates = ", ".join(
            f"{column} = EXCLUDED.{column}"
            for column in _COLUMNS
            if column != "chunk_id"
        )
        statement = (
            f"INSERT INTO {_TABLE_NAME} ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT (chunk_id) DO UPDATE SET {updates}"
        )
        rows = [self._to_row(node) for node in nodes]
        with self._pool.connection() as connection, connection.cursor() as cursor:
            cursor.executemany(statement, rows)

    @staticmethod
    def _filter_clause(
        filters: Mapping[str, object] | None,
    ) -> tuple[str, list[object]]:
        if not filters:
            return "", []
        clauses: list[str] = []
        params: list[object] = []
        for key, expected in filters.items():
            column = _FILTER_COLUMNS.get(key)
            if column is None:
                raise ValueError(f"不支持的 ParentStore filter 字段：{key}")
            if key == "acl_tags":
                values = (
                    sorted(expected, key=repr)
                    if isinstance(expected, (set, tuple, list))
                    else [expected]
                )
                if not values:
                    raise ValueError("acl_tags filter 不能为空")
                clauses.append("acl_tags && %s::TEXT[]")
                params.append(list(values))
            elif isinstance(expected, (list, tuple, set)):
                values = (
                    sorted(expected, key=repr)
                    if isinstance(expected, set)
                    else list(expected)
                )
                if not values:
                    raise ValueError(f"过滤条件 {key!r} 的候选值不能为空")
                clauses.append(f"{column} = ANY(%s)")
                params.append(values)
            else:
                clauses.append(f"{column} = %s")
                params.append(expected)
        return " AND " + " AND ".join(clauses), params

    def get_many(
        self,
        chunk_ids: Sequence[str],
        *,
        filters: Mapping[str, object] | None = None,
    ) -> dict[str, ChunkNode]:
        """Fetch parent nodes in one round trip, optionally enforcing scope."""
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return {}
        filter_sql, filter_params = self._filter_clause(filters)
        columns = ", ".join(_COLUMNS)
        statement = (
            f"SELECT {columns} FROM {_TABLE_NAME} WHERE chunk_id = ANY(%s){filter_sql}"
        )
        with self._pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(statement, [ids, *filter_params])
            rows = cursor.fetchall()

        by_id = {
            row["chunk_id"]: ChunkNode(
                **{
                    **row,
                    "acl_tags": tuple(row.get("acl_tags") or ()),
                    "metadata": row.get("metadata") or {},
                }
            )
            for row in rows
        }
        return {chunk_id: by_id[chunk_id] for chunk_id in ids if chunk_id in by_id}

    def delete_document_version(
        self,
        document_version_id: str,
        *,
        filters: Mapping[str, object] | None = None,
    ) -> int:
        """Delete one document version, optionally narrowed by authorization scope."""
        filter_sql, filter_params = self._filter_clause(filters)
        statement = (
            f"DELETE FROM {_TABLE_NAME} WHERE document_version_id = %s{filter_sql}"
        )
        with self._pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(statement, [document_version_id, *filter_params])
            return max(int(cursor.rowcount), 0)

    def close(self) -> None:
        """Close only the pool created and owned by this adapter."""
        if self._owns_pool:
            self._pool.close()


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------


def create_parent_store(*, dsn: str | None = None) -> ParentStore:
    """Create the PostgreSQL ParentStore using POSTGRES_DSN or an override."""
    connection_string = dsn or settings.postgres_dsn
    if not connection_string:
        raise ValueError("未配置 POSTGRES_DSN；请在 .env 中设置 PostgreSQL 连接字符串")
    return PostgresParentStore(connection_string)
