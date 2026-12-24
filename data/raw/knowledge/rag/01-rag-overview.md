# Retrieval-Augmented Generation（RAG）概述

## 1. RAG 要解决什么问题

大语言模型的参数知识存在时效性、覆盖范围和可追溯性限制。RAG 在生成答案前，从外部知识源检索相关内容，再把检索证据交给模型生成回答。这样可以更新外部知识而不必重新训练模型，也能让答案关联到具体来源。

典型流程：

```text
用户问题
  -> Query 预处理（可选）
  -> Retriever 检索候选片段
  -> Fusion / Rerank（可选）
  -> Context 构建
  -> LLM 生成
  -> 引用与答案校验
```

## 2. RAG 的两个阶段

### 离线索引阶段

1. 从文件、数据库或网页加载文档。
2. 清洗文本，保留来源、标题、章节等 Metadata。
3. 将长文档切分为 Chunk。
4. 对 Chunk 生成 Embedding，或为全文检索建立倒排索引。
5. 将文本、向量和 Metadata 写入检索存储。

### 在线查询阶段

1. 接收用户 Query。
2. 使用与建库一致的 Embedding 模型编码 Query。
3. 检索 Top-K 候选。
4. 对候选去重、融合、重排或过滤。
5. 将有限的证据片段组装为 Context。
6. 让 LLM 基于证据回答，并在证据不足时明确说明。

## 3. RAG 的主要质量瓶颈

- **Parsing**：PDF 表格、代码块、标题层级解析错误，会在进入检索前损失信息。
- **Chunking**：切得太大导致主题混杂，切得太小导致上下文断裂。
- **Embedding**：模型对领域术语、缩写或中英混合文本的表示能力会影响召回。
- **Retrieval**：只依赖语义相似度可能漏掉精确术语；只依赖关键词又可能漏掉语义表达。
- **Context**：候选过多会引入噪声，候选过少可能丢失关键证据。
- **Generation**：模型可能忽略证据或生成证据不支持的内容。

## 4. 如何判断 RAG 是否有效

不要只凭几条主观问题判断。应准备包含标准答案和相关文档 ID 的评估集，分别测量检索质量、答案质量、延迟和成本。比较 Dense-only、Sparse-only、Hybrid 等方案时，应使用同一份数据集和相同的评估口径。

## 5. 与本项目的对应关系

本项目将文档处理、Embedding、VectorStore、Retriever、RAGService 和 Agent Tool 分层。Agent 负责决定何时调用检索工具；RAG Service 负责执行检索流程。不要把 Agent 的工具调用和底层向量检索混成一个模块。

## 参考资料

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*（2020）：https://arxiv.org/abs/2005.11401
- Milvus RAG Pipeline：https://milvus.io/docs/rag_pipeline.md
