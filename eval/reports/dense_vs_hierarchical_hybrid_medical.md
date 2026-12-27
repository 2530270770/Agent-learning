# Dense Retrieval 与 Hierarchical Hybrid Retrieval 对照实验

- 实验时间（UTC）：2026-12-27T12:49:46.480217+00:00
- Git commit：8ed85564a1da80253ae28d7e9640ee4e831cc922
- Dataset：`eval/datasets/rag_qa.jsonl`
- Dataset SHA256：`da53d9b2c80c8c6b5294c3283f31bc73614c7867da6667e0fed50d8579547c59`
- Query：52（正样本 36 / 负样本 16）
- Corpus SHA256：`c8d286b7ff3e0ebf79c2f4c3604c5fd8133813447e05a440578bed4a57cba8a9`
- Top-K：[1, 3, 5]；重复轮数：3
- 分块：L3 / 扁平 450 Tokens，重叠 64 Tokens

## 检索配置

- Dense Embedding：`BAAI/bge-small-zh-v1.5`
- Flat Dense Collection：`knowledge_chunks_rerank_medical_flat_450`
- Flat Sparse Collection：`knowledge_chunks_rerank_medical_flat_450_sparse`
- Hierarchical Dense Collection：`knowledge_chunks_rerank_medical_450`
- Hierarchical Sparse Collection：`knowledge_chunks_rerank_medical_450_sparse`
- Flat Chunk 数：428；Hierarchical L3 / L2 / L1：322 / 193 / 13
- 候选策略：Dense-only 直接取 Top-K；Hybrid 默认 candidate multiplier=2，RRF k=60；Hierarchical 内部 Leaf 候选扩大 4 倍后再执行 Auto-merging

## 核心指标

| 检索方案 | K | Precision@K | Recall@K | MRR | nDCG@K |
|---|---:|---:|---:|---:|---:|
| flat_dense | 1 | 0.3889 | 0.3889 | 0.3889 | 0.3889 |
| flat_dense | 3 | 0.2593 | 0.7778 | 0.5648 | 0.6197 |
| flat_dense | 5 | 0.1722 | 0.8611 | 0.5856 | 0.6556 |
| flat_hybrid | 1 | 0.5278 | 0.5278 | 0.5278 | 0.5278 |
| flat_hybrid | 3 | 0.2500 | 0.7500 | 0.6296 | 0.6607 |
| flat_hybrid | 5 | 0.1722 | 0.8611 | 0.6560 | 0.7073 |
| hierarchical_dense | 1 | 0.4167 | 0.4167 | 0.4167 | 0.4167 |
| hierarchical_dense | 3 | 0.2685 | 0.8056 | 0.6019 | 0.6548 |
| hierarchical_dense | 5 | 0.1722 | 0.8611 | 0.6144 | 0.6775 |
| hierarchical_hybrid | 1 | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| hierarchical_hybrid | 3 | 0.1574 | 0.4722 | 0.3519 | 0.3829 |
| hierarchical_hybrid | 5 | 0.1444 | 0.7222 | 0.4102 | 0.4869 |

## 关键差分

| 对比（后者 - 前者） | K | Recall Δ | MRR Δ | nDCG Δ |
|---|---:|---:|---:|---:|
| hierarchical_dense → hierarchical_hybrid | 1 | -0.1667 | -0.1667 | -0.1667 |
| hierarchical_dense → hierarchical_hybrid | 3 | -0.3333 | -0.2500 | -0.2718 |
| hierarchical_dense → hierarchical_hybrid | 5 | -0.1389 | -0.2042 | -0.1905 |
| flat_dense → flat_hybrid | 1 | +0.1389 | +0.1389 | +0.1389 |
| flat_dense → flat_hybrid | 3 | -0.0278 | +0.0648 | +0.0410 |
| flat_dense → flat_hybrid | 5 | +0.0000 | +0.0704 | +0.0518 |
| flat_hybrid → hierarchical_hybrid | 1 | -0.2778 | -0.2778 | -0.2778 |
| flat_hybrid → hierarchical_hybrid | 3 | -0.2778 | -0.2778 | -0.2778 |
| flat_hybrid → hierarchical_hybrid | 5 | -0.1389 | -0.2458 | -0.2204 |

## 延迟与上下文成本

| 检索方案 | P50 ms | P95 ms | 平均 ms | 平均上下文 Tokens |
|---|---:|---:|---:|---:|
| flat_dense | 5.49 | 7.29 | 5.83 | 1312.2 |
| flat_hybrid | 10.03 | 12.84 | 10.45 | 1392.3 |
| hierarchical_dense | 5.77 | 7.53 | 6.16 | 1579.2 |
| hierarchical_hybrid | 32.42 | 42.10 | 32.58 | 2679.8 |

## Auto-merging 统计（Hierarchical Hybrid）

- 发生合并的 Query：47 / 52
- Query Merge Rate：0.9038
- 合并 Parent 总数：161
- 被 Parent 替代的 Leaf 总数：324
- Leaf 压缩率：0.3115

## 实验口径

- 所有模式使用同一份 `rag_qa.jsonl`，质量指标只在 36 条可回答 Query 上宏平均。
- 所有模式 Top-K 均按最终返回的 1 / 3 / 5 条计算；不使用 Reranker，Dense 阈值设置为 `min_score=None`。
- `hierarchical_dense` 与 `hierarchical_hybrid` 共享同一套 L3 叶块；前者只走 Dense，后者先做 Dense+BM25 RRF，再执行 L3→L2→L1 Auto-merging。
- `flat_dense` 与 `flat_hybrid` 共享同一套扁平 Chunk；扁平与分层使用不同的切分结构，因此这两组之间同时包含分块和检索架构差异。
- 延迟只统计 `retriever.retrieve()`，包含 Embedding、Dense/Sparse 查询、RRF；分层路径还包含 ParentStore 读取和 Auto-merging，不包含 LLM 生成和上下文格式化。
- 每个模式先对全部 Query 预热，随后测量 3 轮；平均上下文 Tokens 按 `limit_context_by_tokens(max_tokens=10000)` 后统计。
- 负样本用于统计 False Positive / Abstention；质量指标不包含负样本。

## 产物

- 本报告对应的 JSON 含逐 Query 结果、延迟、上下文 Token 和 Auto-merging 明细。
