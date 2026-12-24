# Reranking 与 RAG Context 构建

## 1. Retrieval 与 Reranking 的区别

Retrieval 的目标是从大规模语料中快速召回一批可能相关的候选；Reranking 的目标是对较小候选集做更精细的相关性判断。

常见两阶段架构：

```text
Query
  -> Bi-Encoder / BM25 / Hybrid Retrieval
  -> Top-N Candidates
  -> Cross-Encoder Reranker
  -> Top-K Evidence
  -> Context Builder
  -> LLM
```

## 2. Bi-Encoder 与 Cross-Encoder

### Bi-Encoder

Query 和 Document 分别编码为向量，可预先计算文档向量，适合大规模近邻检索。查询成本较低，但 Query 与 Document 的交互较弱。

### Cross-Encoder

把 Query 与候选 Document 拼接后共同输入模型，模型直接预测相关性。它能更细致地建模 Query-Document 交互，但每个候选都需要单独计算，因此通常用于几十或几百个候选的重排阶段，而不是全库扫描。

## 3. Reranker 的输入与输出

输入通常包含 Query 和候选文本，输出相关性分数或排序结果。重排分数不应与原始 Dense / BM25 分数混为一谈。需要明确：
- 候选数量 N。
- 最终保留数量 K。
- 模型和版本。
- 最大输入长度。
- 超时和失败策略。
- 是否保留原始检索排名和分数用于 Trace。

## 4. Context Builder

检索到的候选并不一定适合直接拼接进 Prompt。Context Builder 可以负责：
- 去除重复或高度重叠片段。
- 按相关性和来源多样性排序。
- 恢复 Parent Chunk 或相邻章节。
- 限制总 Token 数。
- 保留来源、标题、Chunk ID 和引用定位。
- 将证据组织为模型易于理解的结构。

## 5. Evidence 与 Citation

生成答案时应保留证据来源，而不是只把内容拼成一段字符串。每条证据应能追溯到 Document Version 和 Chunk。答案中的引用应指向实际提供给模型的证据，不能仅凭模型生成的 URL 或文件名。

## 6. 失败策略

Reranker Provider 超时不应被伪装成“知识库没有答案”。系统需要区分：
- 检索无候选。
- 检索候选不足。
- Reranker 不可用。
- Context 超出预算。
- LLM Provider 失败。

是否在 Reranker 失败时回退到原始检索排名，应成为明确的策略并通过测试验证。

## 参考资料

- Milvus Hybrid Search Retriever：https://milvus.io/docs/milvus_hybrid_search_retriever.md
- RAG Pipeline：https://milvus.io/docs/rag_pipeline.md
