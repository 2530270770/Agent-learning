# Agent-learning

一个以 LangChain / LangGraph + RAG 为主线的学习项目。当前代码聚焦于统一向量存储、稳定 Chunk 身份、结构化检索结果和可观测 Retrieval Trace；Agent 作为 RAG 的调用入口。

## 当前能力

- Agent：LangChain create_agent 与 @tool，通过本地知识库检索工具调用 RAG Service。
- 流式执行：通过 LangGraph stream_mode=["messages", "updates"] 观察模型文本、工具调用和工具结果。
- 会话持久化：SQLite Checkpointer + thread_id 恢复多轮 Agent 状态。
- RAG 文档管线：TXT / Markdown / PDF / DOCX 加载、Markdown 标题感知切分、稳定 Document / Version / Chunk ID。
- 统一向量存储：FAISS / Milvus 共用 VectorStore 接口。
- 检索契约：ChunkRecord、RetrievalCandidate、RetrievalResult、RetrievalTrace。
- 检索评估：离线评估复用 Agent 使用的 Retriever Adapter。
- 三级 Chunk + Hierarchical Hybrid Retrieval：L1/L2 存 PostgreSQL，L3 Dense + BM25 存独立 Milvus Collections；Agent 默认执行 L3 Hybrid Recall、RRF 和 L3→L2 Auto-merging。扁平 Hybrid Retriever 保留用于对照。

## 分层检索调用链

Agent Tool -> RAGService -> HierarchicalHybridRetriever -> Dense + BM25 并发检索 L3 -> RRF -> PostgreSQL ParentStore -> Auto-merging -> Token Budget -> Agent Context。

## 更新分层知识库

启动 PostgreSQL 和 Milvus 后运行构建命令。该过程使用确定性 ID + upsert 更新 parent metadata，不会清空现有扁平 Collection：

    uv run python -m scripts.build_hierarchical_knowledge_base --backend milvus --bm25

## 测试与代码检查

    uv run pytest tests/test_hierarchical_splitter.py tests/test_parent_store.py tests/test_hierarchical_indexing.py tests/test_hierarchical_retriever.py tests/test_rag_service.py -q
    uv run ruff check app/rag/hierarchical_retriever.py app/rag/factory.py app/rag/service.py app/knowledge/hierarchical_splitter.py app/agent/tools.py tests/test_hierarchical_retriever.py tests/test_rag_service.py
    uv run ruff format --check app/rag/hierarchical_retriever.py app/rag/factory.py app/rag/service.py app/knowledge/hierarchical_splitter.py app/agent/tools.py tests/test_hierarchical_retriever.py tests/test_rag_service.py

测试未在 GitHub 远程执行；请在本地运行以上命令验证。
