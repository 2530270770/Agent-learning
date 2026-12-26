# Hierarchical Indexing Pipeline：三级 Chunk 写入 PostgreSQL + Milvus

## 1. 本阶段目标

把已完成的 `HierarchicalSplitter` 和 `PostgresParentStore` 真正接入离线建库流程，同时不改变现有扁平建库和 Agent 检索。

存储分工：

| 层级 | 内容 | 存储 | 用途 |
|---|---|---|---|
| L1 | Document Root | PostgreSQL `parent_chunks` | 文档级上下文 |
| L2 | Parent Chunk | PostgreSQL `parent_chunks` | 章节/段落组上下文 |
| L3 | Leaf Chunk | Milvus Dense Collection | 向量召回 |
| L3（可选） | Leaf Chunk 文本 | 独立 Milvus BM25 Collection | Sparse 召回 |

## 2. 调用链

```text
scripts/build_hierarchical_knowledge_base.py
        |
        v
app/rag/hierarchical_indexing.py
        |
        +--> load_documents()
        |
        +--> HierarchicalSplitter.split_documents()
        |       |
        |       +--> L1 / L2 / L3 ChunkNode
        |
        +--> _validate_hierarchy()
        |       |
        |       +--> 校验 ID 唯一
        |       +--> L2 -> L1
        |       +--> L3 -> L2
        |       +--> document_version_id / root_chunk_id 一致
        |
        +--> EmbeddingModel.encode_documents(L3)
        |
        +--> ParentStore.upsert(L1 + L2)
        |
        +--> VectorStore.update(L3)
        |       |
        |       +--> knowledge_chunks_hierarchical
        |       +--> 可选 knowledge_chunks_hierarchical_sparse
        |
        +--> flush + hierarchical manifest
```

## 3. 关键文件

| 文件 | 职责 |
|---|---|
| `app/knowledge/chunk_models.py` | L1/L2/L3 统一数据契约 |
| `app/knowledge/hierarchical_splitter.py` | 从 KnowledgeDocument 生成三级 Chunk |
| `app/rag/parent_store.py` | ParentStore Protocol |
| `app/rag/postgres_parent_store.py` | PostgreSQL L1/L2 CRUD |
| `app/rag/parent_store_factory.py` | 根据 POSTGRES_DSN 创建 ParentStore |
| `app/rag/hierarchical_indexing.py` | 分层建库编排、关系校验、Embedding、双存储写入和 Manifest |
| `scripts/build_hierarchical_knowledge_base.py` | 独立 CLI 入口 |
| `tests/test_hierarchical_indexing.py` | Fake Adapter 的 Pipeline 单元测试 |
| `tests/test_postgres_parent_store_integration.py` | 可选真实 PostgreSQL CRUD 集成测试 |

## 4. 为什么使用独立 Milvus Collection

当前 Agent / Hybrid Retriever 仍使用原有扁平 Collection。分层建库写入：

- Dense：`knowledge_chunks_hierarchical`
- Sparse（可选）：`knowledge_chunks_hierarchical_sparse`

这样不会把旧扁平 Chunk 和新 L3 混在一起，也不会因为分层建库误清空当前线上（开发环境）知识库。当前 Agent 还没有切换到分层 Collection；本阶段只完成分层数据的构建和持久化。

Collection 名称可通过以下配置修改：

- `MILVUS_HIERARCHICAL_COLLECTION_NAME`
- `MILVUS_HIERARCHICAL_SPARSE_COLLECTION_NAME`

## 5. 建库命令

先安装可选依赖：

```powershell
uv sync --extra postgres --extra milvus
```

启动 PostgreSQL 和 Milvus：

```powershell
docker compose -f docker-compose.postgres.yml up -d
docker compose -f docker-compose.milvus.yml up -d
```

确保 `.env` 已配置 `POSTGRES_DSN`、`MILVUS_URI`。构建 Dense L3：

```powershell
uv run python -m scripts.build_hierarchical_knowledge_base --backend milvus
```

同时构建独立 BM25 Sparse Collection（推荐用于后续 Hybrid Retrieval）：

```powershell
uv run python -m scripts.build_hierarchical_knowledge_base --backend milvus --bm25
```

切分长度按 `BAAI/bge-small-zh-v1.5` Tokenizer 统计，单位是 Token，不是字符。默认 L2=2000 Token、L3=450 Token、L3 overlap=64 Token。可调整切分和批大小：

```powershell
uv run python -m scripts.build_hierarchical_knowledge_base --backend milvus --bm25 --parent-chunk-size 2000 --leaf-chunk-size 450 --leaf-chunk-overlap 64 --batch-size 64
```

构建成功后会输出 L1/L2/L3 数量、Collection 名称和 Manifest 路径：`data/index/hierarchical_milvus_manifest.json`。

## 6. 测试与真实 PostgreSQL 验证

Fake Adapter 单元测试：

```powershell
uv run pytest tests/test_hierarchical_splitter.py tests/test_parent_store.py tests/test_hierarchical_indexing.py -q
```

真实 PostgreSQL CRUD 测试：

```powershell
$env:RUN_POSTGRES_INTEGRATION = "1"
uv run pytest tests/test_postgres_parent_store_integration.py -q
Remove-Item Env:RUN_POSTGRES_INTEGRATION
```

代码风格：

```powershell
uv run ruff check app/rag/hierarchical_indexing.py scripts/build_hierarchical_knowledge_base.py tests/test_hierarchical_indexing.py tests/test_postgres_parent_store_integration.py
uv run ruff format --check app/rag/hierarchical_indexing.py scripts/build_hierarchical_knowledge_base.py tests/test_hierarchical_indexing.py tests/test_postgres_parent_store_integration.py
```

## 7. 版本、幂等和失败语义

- Chunk ID 基于 document version、chunker version、层级、父 ID、序号和内容 Hash，重复构建同一输入会得到相同 ID。
- Milvus 使用 `VectorStore.update()`（Milvus upsert），而不是 insert；重复执行同一构建不会因为主键已存在而失败。
- PostgreSQL 使用 ParentStore.upsert()。
- 新的内容版本会生成新的 `document_version_id` 和 Chunk ID；旧版本不会被本 Pipeline 自动删除。
- 目前 PostgreSQL 和 Milvus 之间没有分布式事务。若某一步失败，函数会抛出异常且不会写 Manifest；已成功写入的部分数据可能保留。使用相同输入重跑可通过 upsert 补齐。正式版本切换和旧版本回收属于后续 Document Catalog / Candidate Publish 阶段。
- 由于 L1/L2 与 L3 分属不同系统，Manifest 只在本次所有写入和 Flush 成功后落盘；它是构建结果记录，不代表当前 Agent 已经切换检索 Collection。

## 8. 当前边界与下一步

**本阶段已实现的范围：** 三级切分、父子关系校验、PostgreSQL L1/L2 写入、Milvus L3 Dense 写入、可选 BM25 写入、独立 Collection、Manifest、Fake Adapter 测试和真实 PostgreSQL CRUD 测试入口。

**尚未实现：**

1. 当前 Agent / RAGService 尚未从原扁平 Collection 切换到 hierarchical Collection。
2. Hierarchical Retriever 尚未实现：检索 L3 后按 parent_chunk_id 回查 L2/L1。
3. Auto-merging 尚未实现：统计同一父节点命中的子块，达到阈值后替换为父块。
4. 尚未接入 Redis Parent Cache。
5. 旧 document version 的活动版本指针、原子发布和回收尚未实现。

下一步直接实现 Hierarchical Retriever + Auto-merging，并用固定 Dataset 比较普通 L3 检索与 Auto-merging 的 Recall@K、MRR、上下文长度和答案 Groundedness。不要再扩展 ParentStore CRUD。
