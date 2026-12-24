# PostgreSQL Parent Store

## 目标与边界

本阶段为三级 Chunk 增加父块存储能力：

- PostgreSQL：保存 L1 Document Root 和 L2 Parent。
- Milvus：继续保存 L3 Leaf，承担 Dense / BM25 检索。
- ParentStore：定义上层统一 CRUD 契约；RAG 检索策略不依赖 PostgreSQL SDK。

本次不改现有 `build_knowledge_base`、Agent Tool 或 Hybrid Retriever。新建的 HierarchicalSplitter 仍需由后续分层建库入口显式调用。

## 文件职责

| 文件 | 职责 |
|---|---|
| `app/rag/parent_store.py` | ParentStore Protocol，定义 upsert / get_many / delete_document_version / close |
| `app/rag/postgres_parent_store.py` | psycopg 连接池、表结构、索引、事务和 SQL 实现 |
| `app/rag/parent_store_factory.py` | 根据 POSTGRES_DSN 创建 PostgreSQL adapter |
| `tests/test_parent_store.py` | In-memory Fake、协议行为和 PostgreSQL SQL adapter 单元测试 |
| `docker-compose.postgres.yml` | 本地 PostgreSQL 17 开发服务 |

## 数据表

表名：`parent_chunks`

- `chunk_id`：主键，使用 ChunkNode 的稳定 ID。
- `document_id` / `document_version_id`：逻辑文档和不可变版本。
- `chunk_level`：只允许 1 或 2。
- `parent_chunk_id`：L2 指向 L1；自引用外键。
- `root_chunk_id`：L1 指向自己，L2 指向所属 L1。
- `content`、`source`、`chunk_index`、`content_hash`、`chunker_version`：文本和切分身份。
- `tenant_id`、`user_id`、`owner_id`、`knowledge_base_id`、`acl_tags`：检索时重新校验的授权范围。
- `metadata`：JSONB，保留扩展元数据。

数据库约束保证只允许 L1/L2，且 L1/L2 的 parent/root 基本关系合法。L2 对 L1 的外键采用 deferred constraint，因此同一事务中先 upsert Root、再 upsert Parent 即可。跨节点的 document_version / root 一致性仍由建库服务在写入前验证。

## API 语义

`upsert(nodes)`

- 空批次、重复 ID、包含 L3 都会报错。
- 以 chunk_id 为主键，冲突时更新内容和元数据。
- 整批在同一个 PostgreSQL 事务中执行。

`get_many(chunk_ids, filters=...)`

- 一次 SQL 查询批量获取父块。
- 返回 `{chunk_id: ChunkNode}`，不存在或被 scope filter 排除的 ID 不返回。
- 返回顺序遵循传入 ID 的顺序。
- 支持 document / version / parent / root / tenant / user / owner / knowledge_base / ACL filters。
- 普通字段支持精确匹配和候选列表；ACL 列表使用 PostgreSQL 数组 overlap（命中任意一个标签）。

调用 ParentStore 时必须把当前请求的 tenant / user / knowledge_base / ACL scope 传入 filters。Milvus 过滤不是授权的唯一边界；从 PostgreSQL 回查上下文时必须再次过滤。

`delete_document_version(version_id, filters=...)`

- 按不可变版本删除 L1/L2。
- 可附加授权范围，返回数据库删除行数。
- 版本更新应创建新的 document_version_id，不应原地覆盖旧版本身份。

## 本地启动

安装可选依赖：

```powershell
uv lock
uv sync --extra postgres
```

启动 PostgreSQL：

```powershell
docker compose -f docker-compose.postgres.yml up -d
docker compose -f docker-compose.postgres.yml ps
```

在本地 `.env` 添加（开发默认凭据仅用于本机实验）：

```dotenv
POSTGRES_DSN=postgresql://kb_pa:kb_pa_dev_password@localhost:5432/kb_pa
```

创建 ParentStore 时会幂等创建表和索引：

```python
from app.rag.parent_store_factory import create_parent_store

store = create_parent_store()
try:
    # roots_and_parents 是 HierarchicalSplitter 输出中 level 为 1/2 的节点
    store.upsert(roots_and_parents)
finally:
    store.close()
```

## 测试

不需要真实 PostgreSQL 的单元测试：

```powershell
uv run pytest tests/test_parent_store.py -q
uv run ruff check app/rag/parent_store.py app/rag/postgres_parent_store.py app/rag/parent_store_factory.py tests/test_parent_store.py
uv run ruff format --check app/rag/parent_store.py app/rag/postgres_parent_store.py app/rag/parent_store_factory.py tests/test_parent_store.py
```

真实数据库连通性和持久化验证是下一次集成验收，不应把 Fake 测试当成真实 PostgreSQL 已验证。
