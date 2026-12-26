# Agent-learning

一个以 **LangChain / LangGraph + RAG** 为主线的学习项目。当前代码聚焦于统一向量存储、稳定 Chunk 身份、结构化检索结果和可观测 Retrieval Trace；Agent 作为 RAG 的调用入口。

## 当前能力

- **Agent**：LangChain `create_agent` 与 `@tool`，通过本地知识库检索工具调用 RAG Service。
- **流式执行**：通过 LangGraph `stream_mode=["messages", "updates"]` 观察模型文本、工具调用和工具结果。
- **会话持久化**：SQLite Checkpointer + `thread_id` 恢复多轮 Agent 状态。
- **RAG 文档管线**：TXT / Markdown / PDF / DOCX 加载、Markdown 标题感知递归切分；使用 BGE Tokenizer 按 Token 计长，并维护稳定 Document / Version / Chunk ID。
- **统一向量存储**：FAISS / Milvus 共用 `VectorStore` 接口；离线构建和在线检索走同一套存储抽象。
- **检索契约**：`ChunkRecord`、`RetrievalCandidate`、`RetrievalResult`、`RetrievalTrace`。
- **检索评估**：离线评估复用 Agent 使用的 DenseRetriever Adapter。
- **三级 Chunk + Hierarchical Hybrid Retrieval**：L1/L2 存 PostgreSQL，L3 Dense + BM25 存独立 Milvus Collections；Agent 默认执行 L3 Hybrid Recall、RRF 和 L3→L2 Auto-merging。扁平 Hybrid Retriever 保留用于对照。

## 目录结构

```text
Agent-learning/
├── app/
│   ├── agent/                 # Agent Factory、模型和 RAG / Web / Weather Tools
│   ├── knowledge/             # Loader、Splitter、Document Pipeline、Embedding、Context
│   ├── rag/                   # Retrieval contracts、VectorStore、Adapter、Indexing、Service
│   ├── safe/                  # 外部 HTTP 请求安全封装
│   └── config.py
├── data/
│   ├── raw/knowledge/         # 知识库源文档
│   └── index/                 # FAISS 数据与索引 Manifest
├── eval/
│   ├── datasets/              # 人工标注检索评估集
│   ├── reports/               # 历史基线与实验报告
│   └── retrieval/             # 检索指标与错误分析
├── scripts/
│   ├── assistant_langchain.py
│   ├── build_knowledge_base_langchain.py
│   ├── build_hierarchical_knowledge_base.py
│   ├── evaluate_retrieval.py
│   └── inspect_dense_vectors.py
├── tests/
└── 进阶流程.md
```

## 核心数据流

### 离线建库

```text
source documents
    -> app.knowledge.loader
    -> app.knowledge.splitter (BGE Tokenizer, token-based chunking)
    -> app.knowledge.pipeline (stable IDs)
    -> EmbeddingModel.encode_documents
    -> VectorRecord
    -> VectorStore.add
    -> FAISS / Milvus
```

### 在线检索

```text
Agent Tool / Evaluation
    -> RAGService
    -> RAGService
    -> HierarchicalHybridRetriever
        -> Dense + BM25 并发检索 L3
        -> RRF Fusion
        -> PostgreSQL ParentStore
        -> L3 → L2 Auto-merging
        -> Token Budget
    -> Agent Context
```

`VectorStore.search()` 接收统一的 `filters`：Milvus 将其编译为原生标量 / JSON Filter，在数据库检索时执行；FAISS 在本地元数据上先过滤，再对候选向量排序。`VectorStoreDenseRetriever` 负责 Query Embedding、分数阈值、Trace 和统一 RAG 契约映射。不要绕过 Adapter 让上层业务直接依赖 FAISS / Milvus 返回结构。

## 环境配置

项目使用 Python 3.14+ 和 uv：

```bash
uv sync
```

在根目录创建 `.env`：

```dotenv
OPENAI_API_KEY=你的_API_Key
OPENAI_BASE_URL=https://api.llm.ustc.edu.cn/v1
LLM_MODEL=deepseek-flash
LLM_THINKING_ENABLED=false
TAVILY_API_KEY=你的_Tavily_API_Key
APP_ENV=dev
LOG_LEVEL=INFO
VECTOR_STORE_BACKEND=faiss
FAISS_INDEX_DIR=data/index/langchain_faiss
MILVUS_URI=http://localhost:19530
MILVUS_COLLECTION_NAME=knowledge_chunks
MILVUS_METRIC_TYPE=IP
```

不要将真实 API Key 或本地数据文件提交到 Git。

PostgreSQL ParentStore 是可选能力，安装依赖并配置 `POSTGRES_DSN`：

```bash
uv sync --extra postgres
# 在另一个终端启动本地 PostgreSQL

docker compose -f docker-compose.postgres.yml up -d
```

实现和使用说明见 [`learningnote/PostgreSQL Parent Store.md`](learningnote/PostgreSQL%20Parent%20Store.md)。分层建库说明见 [`learningnote/Hierarchical Indexing Pipeline.md`](learningnote/Hierarchical%20Indexing%20Pipeline.md)。

## 运行

### 构建知识库

将知识文档放入 `data/raw/knowledge/`：

```bash
uv run python -m scripts.build_knowledge_base_langchain
```

默认使用 `.env` 中的 `VECTOR_STORE_BACKEND`（默认 `faiss`）。如需使用 Milvus，先执行 `uv sync --extra milvus` 并启动 Milvus 服务。每次构建默认全量重建所选后端。

### 启动 Milvus（真实服务端）

项目提供固定版本的 Milvus Standalone Compose，端口只绑定本机：

```bash
docker compose -f docker-compose.milvus.yml up -d
docker compose -f docker-compose.milvus.yml ps
uv sync --extra milvus
```

确认 `.env` 中的 Milvus 配置：

```dotenv
VECTOR_STORE_BACKEND=milvus
MILVUS_URI=http://localhost:19530
MILVUS_COLLECTION_NAME=knowledge_chunks
MILVUS_METRIC_TYPE=IP
```

执行真实服务 Smoke Test。测试使用独立的 `knowledge_chunks_smoke` Collection，不会清空正式知识库：

```bash
uv run python -m scripts.milvus_smoke --mode write
uv run python -m scripts.milvus_smoke --mode verify
```

持久化验证：先运行 `write`，重启 Milvus 容器，再运行 `verify`：

```bash
docker compose -f docker-compose.milvus.yml restart standalone
uv run python -m scripts.milvus_smoke --mode verify
```

正式构建和检索：

```bash
uv run python -m scripts.build_knowledge_base_langchain --backend milvus
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5
```

Milvus 使用 FLAT 精确检索作为第一版基线；FAISS 保留作对照。更多验收步骤见 [阶段 2.4 真实 Milvus 集成验证](learning-note/阶段2.4真实Milvus集成验证.md)。

### 构建三级分层知识库

分层建库使用独立 Collection，不会覆盖现有扁平知识库。先启动 PostgreSQL 和 Milvus，并配置 `POSTGRES_DSN`：

```powershell
docker compose -f docker-compose.postgres.yml up -d
uv run python -m scripts.build_hierarchical_knowledge_base --backend milvus --bm25
```

L1/L2 写入 PostgreSQL，L3 写入 `knowledge_chunks_hierarchical`；`--bm25` 会额外写入 `knowledge_chunks_hierarchical_sparse`。Agent 的 retrieve_information 已默认切换到分层检索。更新 Auto-merging 所需的 Parent metadata 后，需要重新运行一次分层建库命令；确定性 ID + upsert 会更新原 Parent，不会清空扁平 Collection。

### 启动 Agent

```bash
uv run python -m scripts.assistant_langchain
```

启动时会生成 `thread_id`。退出后可通过相同 ID 恢复：

```bash
uv run python -m scripts.assistant_langchain --thread-id <thread-id>
```

SQLite Checkpoint 默认保存在 `data/checkpoints/agent.sqlite3`。

### 离线检索评估

先完善 `eval/datasets/rag_qa.jsonl` 中的人工标注，再运行：

```bash
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5
```

评估默认使用与 Agent 相同的 DenseRetriever Adapter。

### 向量检查

```bash
uv run python -m scripts.inspect_dense_vectors --limit 20
```

## 测试与代码检查

```bash
uv run pytest -q
uv run ruff check app scripts eval tests
```

离线单元测试不应依赖真实模型 API；Milvus 真实服务的 Schema、Index、写入和重启恢复仍需单独进行集成验证。
