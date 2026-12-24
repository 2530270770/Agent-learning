# Hybrid Search 与 RRF

## 1. 为什么需要 Hybrid Search

Dense Retrieval 和 Sparse Retrieval 擅长处理不同类型的查询：

- **Dense**：通过 Embedding 向量计算语义相似度，适合表达方式不同但含义接近的查询。
- **Sparse / BM25**：通过词项匹配和倒排检索，适合专有名词、缩写、产品名、错误码等精确词汇。
- **Hybrid**：同时执行两路检索，再融合候选排名，降低单一路径漏召回的概率。

当前项目的 Sparse 路径使用 Milvus BM25 Function，查询时直接传原始文本，不需要在应用侧生成 Sparse Vector。

## 2. 为什么不能直接相加原始分数

Dense 的 IP/COSINE 分数和 BM25 分数来自不同计算机制，数值范围和分布不一致。例如 Dense 可能是 0.7，而 BM25 可能是 6.2。直接相加会让某一路因为数值尺度而主导结果。

RRF 不比较原始分数，只比较各路排名，因此适合融合异构检索器。

## 3. RRF 公式

对候选文档 d：

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

- R：参与融合的检索列表。
- rank：候选在某一路中的名次，从 1 开始。
- k：平滑常数，常用默认值为 60。
- 如果候选没有出现在某一路，该路不贡献分数。

同一 chunk 同时出现在 Dense 和 Sparse 结果中，会获得两次贡献，通常比只被一路召回的候选排名更靠前。

## 4. 项目中的调用链

\`retrieve_information\`（Agent Tool）
→ \`RAGService.retrieve_context()\`
→ \`RAGService.retrieve()\`
→ \`HybridRetriever.retrieve()\`
→ \`DenseRetriever.retrieve()\` + \`MilvusSparseRetriever.retrieve()\`
→ 按 \`chunk_id\` 合并
→ RRF 计算
→ 最终 Top-K
→ \`RetrievalResult\`
→ 格式化为 Agent 上下文。

## 5. 关键实现文件

| 文件 | 职责 |
|---|---|
| \`app/rag/retriever.py\` | Dense、Sparse、Hybrid 共用的 Retriever Protocol |
| \`app/rag/hybrid_retriever.py\` | 双路调用、chunk 去重、RRF 排名、融合 Trace |
| \`app/rag/dense_retriever.py\` | Dense 检索接口 |
| \`app/rag/sparse_retriever.py\` | Milvus BM25 检索适配器 |
| \`app/rag/factory.py\` | 缓存并组装两路 Retriever |
| \`app/rag/service.py\` | 面向 Agent 的统一应用服务 |

## 6. 参数与分数语义

- 最终 \`top_k\` 默认 5。
- 每路候选池默认扩大为最终 Top-K 的 2 倍，以便融合时有更多候选可选。
- RRF 平滑常数默认 \`rrf_k=60\`。
- \`min_score\` 只传给 Dense 路径；BM25 不接收 Dense 的阈值。
- 融合后的 \`RetrievalCandidate\` 使用 \`retriever="hybrid"\`，并分别保留 \`dense_rank\`、\`sparse_rank\` 和 \`rrf_score\`。不把两个原始分数塞进一个字段。
- Trace 的 \`retrieval_mode\` 为 \`hybrid\`，参数中记录两路 trace ID、候选数、候选池大小和 RRF 参数。

## 7. 运行前提与验证

Hybrid 默认需要：
1. Dense 向量库已经构建。
2. Milvus 服务可用。
3. BM25 Collection 已通过 \`uv run python -m scripts.build_knowledge_base_langchain --backend milvus --bm25\` 构建。

如果 BM25 Collection 还没有文档，Sparse 分支可能返回空列表，此时融合结果退化为 Dense 结果；如果 Milvus 服务不可用，错误会向上抛出，不会静默伪装成 Dense-only。

运行测试：

\`\`\`powershell
uv run pytest tests/test_hybrid_retriever.py tests/test_rag_service.py tests/test_rag_factory.py -q
uv run pytest -q
\`\`\`

## 8. 生命周期

\`get_hybrid_retriever()\` 缓存 Hybrid 实例，并复用工厂缓存的 Dense / Sparse 实例。应用关闭时调用 \`close_hybrid_retriever()\`，会清理 Hybrid 缓存并分别关闭两路资源。
