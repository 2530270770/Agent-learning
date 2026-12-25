# Reranker 评估实验报告

> 实验日期：2026-12-25  
> 项目阶段：阶段五——Reranker + Evidence Pack + Citation  
> 实验报告来源：`eval/reports/reranker_comparison.md` 与对应 JSON 原始结果

## 1. 实验目的

本实验用于验证在现有 Hybrid Retrieval（Dense + BM25 + RRF）之后增加 Cross-Encoder Reranker，是否能够改善候选文档的相关性排序，以及这种质量提升需要付出多少额外检索延迟。

本实验重点回答三个问题：

1. Reranker 能否把真正相关的 Chunk 排到更靠前的位置？
2. Reranker 对 Top-1、Top-3、Top-5 的检索质量分别有何影响？
3. 排序质量提升带来了多大的延迟开销，是否值得在当前 RAG 链路中启用？

## 2. 实验配置

| 项目 | 配置 |
|---|---|
| 数据集 | `eval/datasets/rag_qa_expanded.jsonl` |
| Query 总数 | 143 |
| 可回答 Query | 95 |
| Negative Query | 48 |
| 检索路径 | Hierarchical Retrieval |
| Dense 后端 | Milvus |
| Dense Collection | `knowledge_chunks_hierarchical` |
| Sparse Collection | `knowledge_chunks_hierarchical_sparse` |
| Hybrid 融合 | Reciprocal Rank Fusion（RRF） |
| RRF 参数 | k = 60 |
| Reranker | `BAAI/bge-reranker-v2-m3` |
| Candidate Multiplier | 3 |
| Top-K | 1、3、5 |
| 重复次数 | 3 |
| 每种方法样本数 | 429（143 × 3） |

### 2.1 对比方法

- **RRF（Baseline）**：Dense 和 BM25 分别检索候选结果，再通过 RRF 融合排序，直接返回 Top-K。
- **RRF + Reranker**：先执行相同的 Dense、BM25 和 RRF 流程，扩大候选池，再使用 Cross-Encoder 对 Query-Chunk 对进行相关性打分，重新排序后返回 Top-K。

Candidate Multiplier 为 3，表示为最终 Top-K 准备更大的候选集合，再由 Reranker 负责精排。两组实验使用相同的候选检索路径，以尽量隔离 Reranker 本身带来的变化。

### 2.2 统计口径

- Precision、Recall、MRR 和 nDCG 按可回答 Query 计算，并对可回答 Query 做宏平均。
- 延迟统计包含 Dense、BM25、RRF 和 Cross-Encoder 打分过程，不包含 LLM 生成。
- 两种检索路径均对数据集 Query 进行预热；首次 warm-up 请求不计入测量。
- 每种方法共执行 3 轮，报告记录重复实验后的统计结果。

**重要说明：** 数据集中虽然包含 48 条 Negative Query，但当前报告中的检索质量指标只对 95 条可回答 Query 做宏平均。因此，这份报告不能单独证明系统对无证据问题的拒答能力；该能力需要在后续 Evidence Pack / Citation 阶段单独评估。

## 3. 实验结果

### 3.1 检索质量与延迟

| 方法 | K | Precision@K | Recall@K | MRR | nDCG@K | P50 延迟(ms) | P95 延迟(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| RRF | 1 | 0.5053 | 0.5000 | 0.5053 | 0.5053 | 82.89 | 112.97 |
| RRF | 3 | 0.2807 | 0.8316 | 0.6456 | 0.6932 | 82.89 | 112.97 |
| RRF | 5 | 0.1937 | 0.9579 | 0.6751 | 0.7458 | 82.89 | 112.97 |
| RRF + Reranker | 1 | 0.7368 | 0.7316 | 0.7368 | 0.7368 | 760.19 | 1924.51 |
| RRF + Reranker | 3 | 0.3088 | 0.9158 | 0.8228 | 0.8470 | 760.19 | 1924.51 |
| RRF + Reranker | 5 | 0.1937 | 0.9579 | 0.8328 | 0.8647 | 760.19 | 1924.51 |

### 3.2 Reranker 相对 RRF 的指标变化

| 指标 | K=1 变化 | K=3 变化 | K=5 变化 |
|---|---:|---:|---:|
| Precision@K | +0.2316 | +0.0281 | 0.0000 |
| Recall@K | +0.2316 | +0.0842 | 0.0000 |
| MRR | +0.2316 | +0.1772 | +0.1577 |
| nDCG@K | +0.2316 | +0.1538 | +0.1189 |

## 4. 结果分析

### 4.1 Top-1 相关性明显提升

加入 Reranker 后：

- Precision@1 从 0.5053 提升到 0.7368。
- Recall@1 从 0.5000 提升到 0.7316。
- MRR 从 0.5053 提升到 0.7368。
- nDCG@1 从 0.5053 提升到 0.7368。

这说明在当前数据集上，Cross-Encoder 能更有效地把相关 Chunk 排在首位。对于只使用少量上下文、或者希望优先向 LLM 提供最相关证据的场景，Top-1 的改善尤其有价值。

### 4.2 Top-3 的排序质量也有改善

在 K=3 时，Recall 从 0.8316 提升到 0.9158，MRR 从 0.6456 提升到 0.8228，nDCG 从 0.6932 提升到 0.8470。

这表明收益不只发生在第一条结果上：相关 Chunk 在前三条结果中的覆盖率和排序位置也得到改善。

### 4.3 Top-5 Recall 没有变化，但排序仍然改善

K=5 时，两种方法的 Recall 都是 0.9579，Precision 都是 0.1937；但 MRR 从 0.6751 提升到 0.8328，nDCG 从 0.7458 提升到 0.8647。

这说明当前候选召回阶段已经能够把大部分相关 Chunk 放进 Top-5，Reranker 的主要作用是调整已有候选项的顺序，而不是凭空找回候选池中不存在的相关文档。

因此，Reranker 不能替代 Dense / Sparse 召回。若相关 Chunk 没有进入候选池，单纯重排无法解决召回缺失问题。

### 4.4 延迟开销显著

| 延迟指标 | RRF | RRF + Reranker | 变化 |
|---|---:|---:|---:|
| P50 | 82.89 ms | 760.19 ms | 约 9.17 倍 |
| P95 | 112.97 ms | 1924.51 ms | 约 17.04 倍 |

当前 Cross-Encoder 带来了明显的额外计算开销，尤其是 P95 延迟。该实验的延迟统计不包含 LLM 生成，因此它反映的是检索链路本身的成本，而不是完整问答端到端延迟。

这意味着 Reranker 是一个质量与延迟之间的权衡：它改善了相关性排序，但不适合在没有延迟预算考量的情况下被视为“免费优化”。

## 5. 结论与当前采用策略

在本次 143 条 Query 的评估集上，RRF + Cross-Encoder 相比单独 RRF 有明确的排序质量收益：

1. Top-1 Precision、Recall、MRR 和 nDCG 均有明显提升。
2. Top-3 Recall、MRR 和 nDCG 也得到改善。
3. Top-5 Recall 不变，但 MRR 和 nDCG 仍然提升，说明主要收益来自重排。
4. P50 延迟约增加到原来的 9.17 倍，P95 约增加到原来的 17.04 倍，延迟成本不可忽略。

**当前阶段结论：保留 Reranker 能力，并将其作为可配置的检索精排组件。** 对排序质量要求较高的路径可以启用；对延迟敏感的场景，应保留通过 `RERANKER_ENABLED=false` 关闭的能力。后续若有明确的性能目标，再针对候选池大小、批处理参数、最大输入长度和设备配置进行优化，不把继续调参作为当前阶段的前置条件。

## 6. 实验局限与后续工作

本次实验还有以下边界：

- 评估集规模为 143 条 Query，结果反映的是当前数据集，不应直接推广为所有知识库或业务场景的普遍结论。
- 当前质量指标只对 95 条可回答 Query 做宏平均；48 条 Negative Query 尚未形成独立的拒答/无证据评估指标。
- 延迟不包含 LLM 生成，也不等于完整 Agent 请求的端到端延迟。
- 预热后的实验结果不能代表冷启动时加载模型的耗时。
- 当前结果没有单独比较不同 candidate multiplier、batch size 或 max length，因此不能据此断言当前参数已经最优。

下一步不继续无限扩展 Reranker 调参，而是进入阶段五剩余工作：

1. 建立结构化 Evidence Pack，统一管理 Evidence ID、Chunk、Document、版本、来源和检索分数。
2. 让 Agent 基于 Evidence ID 生成可追溯引用，避免引用不存在或未提供的证据。
3. 对无证据、证据不足和错误 Evidence ID 增加测试，验证拒答与引用校验。
4. 完成引用链路测试后，关闭阶段五，进入后续缓存阶段。

## 7. 相关实现与产物

- 原始实验报告：`eval/reports/reranker_comparison.md`
- 原始 JSON 数据：`eval/reports/reranker_comparison.json`
- 评估脚本：`scripts/evaluate_reranker.py`
- Reranker 实现：`app/rag/reranker.py`
- RAG 相关配置：`app/config.py`、`.env.example`
- Reranker 学习笔记：`learningnote/Reranker原理与实现.md`

复现实验时可在项目环境中运行：

```powershell
uv run python -m scripts.evaluate_reranker --top-k 1 3 5 --repeats 3
```

具体参数以当前分支中的脚本 CLI 为准；实验输出写入 `eval/reports/reranker_comparison.json` 和 `eval/reports/reranker_comparison.md`。
