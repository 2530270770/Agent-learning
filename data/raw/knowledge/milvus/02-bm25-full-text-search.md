# Milvus Full Text Search 与 BM25 Function

## 1. 设计目标

Milvus Full Text Search 允许写入原始文本，并由内置 BM25 Function 生成 Sparse Vector。它把文本分析、BM25 稀疏表示和稀疏检索纳入 Milvus 的 Collection 工作流。

这与外部 Embedding Model 生成 Dense Vector 是两条不同路径。

## 2. Collection Schema 的关键字段

一个典型 BM25 Collection 包含：
- Primary Key：每条实体的唯一标识。
- VARCHAR / TEXT：原始文本字段。
- SPARSE_FLOAT_VECTOR：BM25 Function 输出字段。
- 可选 Dense Vector 字段：支持语义检索。
- 可选 Metadata 字段：用于过滤和来源追踪。

文本字段需要启用 Analyzer。BM25 Function 声明输入文本字段和输出稀疏向量字段。

## 3. 写入流程

```text
原始文本
  -> Analyzer（Tokenizer / Filter）
  -> BM25 Function
  -> Sparse Vector
  -> Sparse Index
```

写入实体时应用提供原始文本；函数根据 Schema 配置生成对应的稀疏向量表示。具体支持的字段类型、参数和限制应以正在使用的 Milvus 版本文档为准。

## 4. 查询流程

查询时提供原始 Query 文本。Milvus 使用对应 Analyzer 处理 Query，再根据 BM25 相关性对文档排序。BM25 分数越高通常表示词项相关性越强。

## 5. Dense + BM25 Hybrid

同一条知识记录可以同时具有 Dense Vector 和 BM25 Sparse Vector。Dense Search 负责语义召回，BM25 负责精确词项召回；随后使用 RRF 或 Weighted Ranker 融合多路结果。

## 6. 常见问题排查

- Schema 缺少文本字段或 Sparse Vector 输出字段。
- 文本字段没有启用 Analyzer。
- Function 的输入 / 输出字段名称与 Schema 不一致。
- Sparse Index 的 Metric 配置错误。
- 当前 Milvus 部署形态或版本不支持所需功能。
- Analyzer 对中文、代码符号和技术标识符的切分不符合预期。

## 参考资料

- Milvus Full Text Search：https://milvus.io/docs/full-text-search.md
- Full Text Search with LangChain：https://milvus.io/docs/full_text_search_with_langchain.md
- Hybrid Search Retriever：https://milvus.io/docs/milvus_hybrid_search_retriever.md
