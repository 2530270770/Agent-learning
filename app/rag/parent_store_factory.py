"""Factory for the configured hierarchical parent store."""
from app.config import settings
from app.rag.parent_store import ParentStore
from app.rag.postgres_parent_store import PostgresParentStore


def create_parent_store(*, dsn: str | None = None) -> ParentStore:
    """Create the PostgreSQL ParentStore using POSTGRES_DSN or an override."""
    connection_string = dsn or settings.postgres_dsn
    if not connection_string:
        raise ValueError(
            "未配置 POSTGRES_DSN；请在 .env 中设置 PostgreSQL 连接字符串"
        )
    return PostgresParentStore(connection_string)
