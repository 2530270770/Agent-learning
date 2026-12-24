# RAG Retrieval Evaluation 指标

## 1. 为什么需要离线评估

检索优化容易出现“少数 Query 看起来更好，但整体退化”的情况。离线评估集应包含 Query、相关文档或 Chunk 标注，以及必要的负样本。Dense、BM25、Hybrid 和 Reranker 应使用相同评估集比较。

## 2. Recall@K

`Recall@K = Top-K 中检索到的相关文档数 / 全部相关文档数`

Recall@K 关注相关证据是否被召回。它适合衡量第一阶段 Retriever 是否漏掉正确材料。

## 3. Precision@K

`Precision@K = Top-K 中相关文档数 / K`

Precision@K 关注返回结果中相关内容的比例。K 固定时，Precision 越高意味着噪声越少。

## 4. Mean Reciprocal Rank（MRR）

对每个 Query，找到第一个相关结果的排名 rank：

`RR = 1 / rank`

若没有相关结果，则 RR 为 0。MRR 是所有 Query 的 RR 平均值。它强调第一个正确结果是否排在前面。

## 5. NDCG@K

NDCG 支持分级相关性标注，能够同时考虑结果相关性等级和排序位置。高相关结果排在前面会获得更高收益；位置越靠后，折损越大。适合评价 Reranker 或多等级标注任务。

## 6. Answer-level 指标

检索指标不等于最终答案质量。RAG 还可以评估：
- Faithfulness：答案是否被提供的 Context 支持。
- Answer Relevancy：答案是否回应用户问题。
- Context Precision：检索 Context 中相关内容的比例。
- Context Recall：回答问题所需的事实是否被 Context 覆盖。

自动评估器也可能有偏差，应结合人工抽样检查。

## 7. 实验设计建议

每次实验记录：
- 数据集版本和样本数。
- Embedding 模型及版本。
- Chunk Size / Overlap。
- Retriever 类型与候选数量。
- RRF 参数或融合方式。
- Reranker 模型与保留数量。
- Recall@K、MRR、NDCG 等指标。
- 平均延迟、P95 延迟和资源开销。

同时按 Query 类型切片分析，例如关键词、概念、定义、比较、步骤、错误排查。总体指标可能掩盖某一类 Query 的退化。

## 参考资料

- Ragas Metrics：https://docs.ragas.io/en/stable/concepts/metrics/
- Milvus RAG Pipeline：https://milvus.io/docs/rag_pipeline.md
