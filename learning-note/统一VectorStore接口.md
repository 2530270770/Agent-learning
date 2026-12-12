# 统一 VectorStore 接口

## 为什么在 DenseRetriever 之外再定义 VectorStore

DenseRetriever 是面向 RAG 查询的接口：它接收原始 query，负责 Query Embedding、Top-K、Metadata Filter、分数阈值、RetrievalCandidate 映射和 RetrievalTrace。

VectorStore 是向量数据访问接口：它接收已经生成好的向量记录，负责 Add、Update、Delete 和原始向量 Search。它不负责 Query Embedding、RAG 阈值策略或 RetrievalTrace。

因此两者不是替代关系：

```text
RAGService
   |
DenseRetriever
   |  query embedding / threshold / trace
   v
FAISS or Milvus retrieval adapter

Knowledge indexing workflow
   |
VectorStore
   |  add / update / delete / raw vector search
   v
FAISS or Milvus storage adapter
```

当前索引和检索流水线均已接入 VectorStore：`KnowledgeBaseBuilder` 将 `Chunk` 编码为 `VectorRecord` 写入配置的后端；`VectorStoreDenseRetriever` 将 Query 编码后调用同一个 VectorStore，再映射回 `RetrievalCandidate` / `RetrievalTrace`。

## 数据契约

- `VectorRecord`：稳定业务 ID、embedding 和 JSON-compatible payload。
- `VectorSearchHit`：后端返回的 ID、原始分数和 payload。
- `VectorStore`：Add / Update / Delete / Search / Close Protocol。

`VectorSearchHit.score` 是后端原始分数。它的方向和含义由后端 metric 决定；不能直接把 IP、COSINE 和 L2 的原始分数混合排序。RAG Retriever 仍负责记录 `score_metric` 和 `score_direction`。

## Adapter

### FaissVectorStore

- 使用 `IndexIDMap2(IndexFlatIP)`，用稳定字符串 ID 映射到 FAISS 内部整数 ID。
- Delete 使用 `remove_ids`，Update 使用 Delete + Add。
- 索引文件保存为 `vectors.faiss`，ID / payload 元数据保存为 `records.json`。
- 该实现是本地单机存储，不提供 Milvus 的服务化、多副本或分布式能力。

### MilvusVectorStore

- Collection 与现有 `MilvusDenseRetriever` 共享 Schema：以 `chunk_id` 为 VARCHAR 主键，包含 Dense `embedding`、检索所需的文档字段和 JSON `metadata`。`VectorRecord.id` 映射到 `chunk_id`，payload 中的字段映射到 Collection 列。
- Add 对应 `insert`，Update 对应 `upsert`，Delete 对应 `chunk_id` 主键过滤删除。这样写入的数据可直接被现有 `MilvusDenseRetriever` 检索。
- 新 Collection 使用 AUTOINDEX，metric 由配置传入。
- 构造器可以创建缺失 Collection 并加载 Collection；真实服务的 Collection Schema / Index 仍需集成验证。

## 知识库构建与在线检索

构建入口 `scripts/build_knowledge_base_langchain.py` 调用 `app.rag.indexing.build_knowledge_base`，执行 Loader → Splitter → 稳定 Chunk ID → BGE Document Embedding → `VectorRecord` → VectorStore。默认全量重建；通过 `--backend faiss` / `--backend milvus` 或 `.env` 的 `VECTOR_STORE_BACKEND` 选择后端。在线 `app/rag/factory.py` 也通过相同工厂创建 VectorStore，并使用同一个 `EmbeddingModel` 做 Query Embedding。这样不会再出现构建写入新索引、检索却读取旧 LangChain FAISS 索引的双轨问题。

```bash
uv run python -m scripts.build_knowledge_base_langchain --backend faiss
# Milvus 需要先启动服务并安装可选依赖
uv sync --extra milvus
uv run python -m scripts.build_knowledge_base_langchain --backend milvus
```

## 创建方式

```python
from app.rag.vector_store_factory import create_vector_store

store = create_vector_store(dimension=512)
try:
    store.add(records)
    hits = store.search(query_vector, top_k=5)
finally:
    store.close()
```

工厂复用当前 `VECTOR_STORE_BACKEND` 配置：`faiss` 或 `milvus`。Milvus 仍需安装可选依赖：

```bash
uv sync --extra milvus
```

## 单元测试

```bash
uv run pytest -q tests/test_vector_store.py
uv run pytest -q tests/test_milvus_retriever.py tests/test_rag_retriever.py
```

当前新增测试使用 Fake Milvus Client，不需要运行真实 Milvus。FAISS Adapter 需要在本地安装依赖后进一步验证索引持久化、重启恢复、删除和更新。

## 当前边界与后续验证

- `VectorStore.search` 是原始向量搜索，不返回 RetrievalTrace；Trace 属于 Retriever / RAG 层。
- 当前 Retriever 对 metadata filter 做统一的结果侧过滤，并在有过滤条件时扩大向量候选窗口；这不是严格等价于后端 pre-filter，复杂过滤和高选择性过滤需要后续增加 VectorStore 原生 filter 能力。
- 第一版使用 IP 默认 metric；如果使用 COSINE / L2，必须确认创建索引时的 metric 与查询时一致。
- Milvus Collection 已存在时，构造器不会自动迁移旧 Schema；Schema 不兼容应显式失败。
- FAISS 的持久化文件和 metadata 文件应作为同一份索引快照管理，备份 / 恢复时不能只复制其中一个。
- 真实 Milvus 的创建、批量写入、Index Build、重启恢复和 FAISS / Milvus Top-K 对照，仍属于阶段 2 的集成验收，不能因 Fake Client 测试通过而标记完成。
