# Agent-learning

一个以 **LangChain / LangGraph** 为主线的 Agent + RAG 学习项目。当前代码聚焦于一条可运行、可测试、可持续演进的工作流；后续技术演进按根目录的 [进阶流程.md](进阶流程.md) 分阶段进行。

## 当前能力

- **模型与任务**：通过 `ChatOpenAI` 接入 OpenAI-compatible API；使用 `ChatPromptTemplate`、LCEL、`StrOutputParser` 和 `with_structured_output`。
- **Agent**：使用 LangChain `create_agent` 与 `@tool`，支持天气查询、Tavily 网页搜索和本地知识库检索。
- **流式执行**：通过 LangGraph `stream_mode=["messages", "updates"]` 同时观察模型文本、工具调用和工具结果。
- **会话持久化**：通过 SQLite Checkpointer 和 `thread_id` 恢复多轮消息状态。
- **RAG**：TXT / Markdown / PDF / DOCX 加载、文本切分、BGE Embedding、统一 VectorStore（FAISS / Milvus）、稳定 Chunk 身份、结构化 RetrievalCandidate / RetrievalResult、Retrieval Trace 和 Token Budget。
- **检索评估**：离线评估与 Agent 共用同一个配置化 `DenseRetriever`，避免评估旧索引实现。

## 目录结构

```text
Agent-learning/
├── app/
│   ├── agent/                 # LangChain 模型、任务、工具、Agent Factory
│   │   ├── llm.py
│   │   ├── tasks.py
│   │   ├── tools.py
│   │   └── factory.py
│   ├── rag/                   # RAG 检索适配器与应用服务
│   │   ├── contracts.py
│   │   ├── tracing.py
│   │   ├── retriever.py             # Chunk 身份与旧索引兼容工具
│   │   ├── vector_store.py          # FAISS / Milvus 数据存储适配器
│   │   ├── vector_store_retriever.py
│   │   ├── indexing.py              # 文档到 VectorRecord 的构建流水线
│   │   └── service.py
│   ├── knowledge/             # 与框架无关的文档和向量化基础能力
│   │   ├── loader.py
│   │   ├── splitter.py
│   │   ├── embeddings.py
│   │   ├── context.py
│   │   └── token_counter.py
│   ├── safe/                  # 外部 HTTP 请求安全封装
│   ├── config.py
│   └── schemas.py
├── eval/
│   ├── datasets/
│   └── retrieval/
├── scripts/
│   ├── assistant_langchain.py
│   ├── build_knowledge_base_langchain.py
│   └── evaluate_retrieval.py
├── tests/
└── 进阶流程.md
```

## 依赖方向

```text
CLI (scripts/)
    |
    v
Agent Factory (app/agent/factory.py)
    |
    +---- Agent Tools (app/agent/tools.py)
    |          |
    |          v
    |      RAG Service (app/rag/service.py)
    |          |
    |          v
    |      DenseRetriever (app/rag/vector_store_retriever.py)
    |          |
    |          +---- VectorStore (FAISS / Milvus)
    |          +---- EmbeddingModel
    |          +---- app/knowledge (loader / splitter / BGE)
    |
    +---- Chat Model (app/agent/llm.py)
    +---- LangChain Tasks (app/agent/tasks.py)

Offline Evaluation (scripts/evaluate_retrieval.py)
    |
    +---- KnowledgeRetriever (与 Agent 共用)
```

分层约束：
1. `scripts/` 只负责 CLI 参数、交互和展示，不实现业务逻辑。
2. `app/agent/` 负责模型调用、Agent 构造和工具定义；不直接操作 FAISS。
3. `app/rag/` 负责检索流程；不依赖 Agent 或 CLI。
4. `app/knowledge/` 只提供文档加载、切分、Embedding、Token 统计等基础能力。
5. Agent Tool 与离线评估必须调用同一个 Retriever，检索策略只维护一份。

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

## 运行

### 构建知识库

将知识文档放入 `data/raw/knowledge/`：

```bash
uv run python -m scripts.build_knowledge_base_langchain
```

默认使用 `.env` 中的 `VECTOR_STORE_BACKEND`（默认 `faiss`）。如需使用 Milvus，先执行 `uv sync --extra milvus` 并启动 Milvus 服务。FAISS 数据保存在 `data/index/langchain_faiss/`；Milvus 使用 `MILVUS_URI` 和 `MILVUS_COLLECTION_NAME`。可通过 `--backend milvus` 临时切换。每次构建默认执行全量重建，会清理所选后端旧记录，避免已删除文档的 Chunk 残留。

### 启动 Agent

```bash
uv run python -m scripts.assistant_langchain --agent
```

启动时会生成 `thread_id`。退出后可通过相同 ID 恢复：

```bash
uv run python -m scripts.assistant_langchain --agent --thread-id <thread-id>
```

SQLite Checkpoint 默认保存在 `data/checkpoints/agent.sqlite3`。

### 运行单项文本任务

```bash
uv run python -m scripts.assistant_langchain --task summary --file data/raw/sample.txt
uv run python -m scripts.assistant_langchain --task classify --text "物流很慢，我希望退款。"
uv run python -m scripts.assistant_langchain --task keywords --text "深度学习、大语言模型和 GPU 推动了生成式 AI 发展。"
uv run python -m scripts.assistant_langchain --task extract --text "某公司在上海发布新模型。"
```

### 离线检索评估

先完善 `eval/datasets/rag_qa.jsonl` 中的人工标注，再运行：

```bash
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5
```

评估默认使用与 Agent 相同的配置化 DenseRetriever（FAISS / Milvus）和 `min_score=0.40`。

## 测试与代码检查

```bash
uv run pytest -q
uv run ruff check app scripts eval tests
```

离线单元测试不应依赖真实模型 API；供应商工具调用、流式协议和 Tavily 的兼容性需要单独做集成验证。

## 后续开发顺序

请从根目录的 [进阶流程.md](进阶流程.md) 开始。该文档包含阶段目标、学习内容、文件修改范围、测试与验收标准。当前整理只负责建立干净的 LangChain 基线，不提前实现路线中的高级 RAG、业务 Run/Event 或 Worker 机制。
