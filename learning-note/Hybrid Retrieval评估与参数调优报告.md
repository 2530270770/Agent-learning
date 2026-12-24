# Hybrid Retrieval：扩充评估集、效果对比与候选池调优报告

> 对应分支：`refactor/langchain-clean-architecture`  
> 记录范围：扩充评估集后的 Dense / Sparse / Hybrid 检索效果，以及 Hybrid candidate multiplier = 1 / 2 的对比。  
> 本文记录的是当前语料和标注数据集上的离线检索实验，不代表对任意知识库或线上流量的性能保证。

## 1. 实验目标

完成 Dense Retrieval 和 Milvus 原生 BM25 Sparse Retrieval 后，将两路检索结果通过 Reciprocal Rank Fusion（RRF）融合为 Hybrid Retrieval。本轮实验主要回答：

1. Sparse 相比 Dense 是否能改善当前知识库的检索效果？
2. Hybrid 是否能利用语义检索和关键词检索的互补性？
3. Hybrid 每个分支取多少候选结果更合适？扩大候选池带来的质量收益是否值得额外延迟？

## 2. 评估数据与实验配置

### 2.1 扩充后的评估集

使用 `eval/datasets/rag_qa_expanded.jsonl`：

| 项目 | 数量 / 内容 |
|---|---:|
| Query 总数 | 143 |
| Positive（有可检索答案） | 95 |
| Negative（知识库中无对应答案） | 48 |
| 知识库文件数 | 111 |
| 评估 Top-K | 1、3、5 |

样本覆盖 Kubernetes、Milvus、RAG、LangChain、Python Infra 等主题。Positive 样本标注相关来源文件和 Markdown 章节路径；Negative 样本标记为不可回答，并记录负样本类型及原因。

扩充数据集的目的不仅是增加样本量，也在于让评估覆盖不同主题、近邻干扰项和跨领域负样本，降低只在少量 Kubernetes 问题上评估所带来的偏差。

### 2.2 检索配置

| 配置项 | 值 |
|---|---|
| Dense Backend | Milvus |
| Dense Collection | `knowledge_chunks` |
| Sparse Collection | `knowledge_chunks_sparse` |
| Embedding | `BAAI/bge-small-zh-v1.5` |
| Embedding 维度 | 512 |
| Dense Metric | IP |
| Sparse 算法 | Milvus BM25 Function |
| Hybrid 融合 | Reciprocal Rank Fusion（RRF） |
| RRF k | 60 |
| Candidate Multiplier | 基线为 2；另做 1 的对照实验 |
| Warmup | 每种检索模式 1 次 |

Dense、Sparse 和 Hybrid 最终都返回相同的 Top-K 数量。Hybrid 会先从两个分支获取候选，再按各自排名进行 RRF 融合，最后截取 Top-K。

## 3. Dense、Sparse、Hybrid 效果对比

以下数据来自 `eval/reports/hybrid_retrieval_comparison.md`，该轮 Hybrid 配置为 candidate multiplier = 2。

### 3.1 检索质量

| 模式 | K | Precision@K | Recall@K | MRR |
|---|---:|---:|---:|---:|
| Dense | 1 | 0.6947 | 0.6895 | 0.6947 |
| Dense | 3 | 0.2912 | 0.8632 | 0.7702 |
| Dense | 5 | 0.1853 | 0.9158 | 0.7823 |
| Sparse | 1 | 0.7579 | 0.7526 | 0.7579 |
| Sparse | 3 | 0.3088 | 0.9158 | 0.8316 |
| Sparse | 5 | 0.1895 | 0.9368 | 0.8358 |
| Hybrid | 1 | 0.7684 | 0.7632 | 0.7684 |
| Hybrid | 3 | 0.3158 | 0.9368 | 0.8404 |
| Hybrid | 5 | 0.1937 | 0.9579 | 0.8446 |

### 3.2 相对 Dense 的变化

| K | 指标 | Dense | Hybrid | 绝对变化 |
|---:|---|---:|---:|---:|
| 1 | Precision@1 | 0.6947 | 0.7684 | +0.0737 |
| 1 | Recall@1 | 0.6895 | 0.7632 | +0.0737 |
| 3 | Recall@3 | 0.8632 | 0.9368 | +0.0737 |
| 3 | MRR | 0.7702 | 0.8404 | +0.0702 |
| 5 | Recall@5 | 0.9158 | 0.9579 | +0.0421 |
| 5 | MRR | 0.7823 | 0.8446 | +0.0623 |

在这组标注数据上，Sparse 整体优于 Dense；Hybrid 又在 Sparse 的基础上取得小幅提升。一个合理的解释是：Dense 更擅长语义相似表达，BM25 对专有名词、类名、函数名、配置键和错误码等精确词项更敏感，两者的候选结果存在互补性。

需要注意，指标提升只说明 Hybrid 在当前评估集上的排序结果更好，不能据此推断所有查询都能获得提升。

### 3.3 延迟

| 模式 | P50 | P95 |
|---|---:|---:|
| Dense | 17.74 ms | 22.86 ms |
| Sparse | 4.93 ms | 6.07 ms |
| Hybrid | 28.96 ms | 34.67 ms |

本轮延迟包含检索过程中的 Embedding、Milvus 查询和 RRF，不包含 LLM 生成；每种模式的 1 次 warm-up 不计入统计。

Hybrid 同时执行两个检索分支，但端到端耗时并不等于两个分支耗时的简单相加。它还包含候选池扩大、线程调度、结果汇总和 RRF 等开销。当前实验中，Hybrid 的质量更好，但延迟明显高于 Sparse 和 Dense。

## 4. Candidate Multiplier 对照实验

### 4.1 参数含义

`hybrid_candidate_multiplier` 控制 Hybrid 每个分支请求的候选数量：

```python
branch_top_k = final_top_k * candidate_multiplier
```

例如最终需要 Top-5：

- multiplier = 1：Dense 取 5 条，Sparse 取 5 条，再进行 RRF。
- multiplier = 2：Dense 取 10 条，Sparse 取 10 条，再进行 RRF。

扩大候选池可能让某个分支中排名靠后、但在另一个分支中有价值的文档进入融合阶段；代价是更多候选数据处理和潜在的检索延迟。

### 4.2 实验结果

两份报告使用相同的 143 条评估 Query、111 个知识库文件、相同的 Milvus Collection、Embedding、Top-K 和 RRF k=60，仅 candidate multiplier 不同。

| Multiplier | Hybrid 指标 | K=1 | K=3 | K=5 |
|---:|---|---:|---:|---:|
| 1 | Precision@K | 0.7579 | 0.3158 | 0.1916 |
| 1 | Recall@K | 0.7526 | 0.9368 | 0.9474 |
| 1 | MRR | 0.7579 | 0.8368 | 0.8389 |
| 2 | Precision@K | 0.7684 | 0.3158 | 0.1937 |
| 2 | Recall@K | 0.7632 | 0.9368 | 0.9579 |
| 2 | MRR | 0.7684 | 0.8404 | 0.8446 |

延迟对比：

| Multiplier | P50 | P95 |
|---:|---:|---:|
| 1 | 27.67 ms | 33.66 ms |
| 2 | 28.03 ms | 39.19 ms |

### 4.3 结果分析

**检索质量：**

- multiplier=2 的 Precision@1 从 0.7579 提升到 0.7684，约增加 1.05 个百分点。
- Recall@3 相同，均为 0.9368。
- Recall@5 从 0.9474 提升到 0.9579，约增加 1.05 个百分点。
- MRR@5 从 0.8389 提升到 0.8446。

这说明扩大候选池在本次实验中带来了小幅排序收益，主要体现在 Top-1 和 Top-5，而不是所有 K 值都明显改善。

**延迟：**

- multiplier=1 的 P50 比 multiplier=2 低 0.36 ms，约 1.28%。
- multiplier=1 的 P95 比 multiplier=2 低 5.53 ms，约 14.11%。

但两次实验是独立运行的，Sparse 基线的 P50/P95 也分别从 4.70/5.38 ms 变化到 5.05/6.73 ms，说明运行环境和测量本身存在波动。尤其是 P50 仅相差 0.36 ms，不能据此断言 multiplier=1 带来了稳定的延迟优化。P95 的差异值得进一步验证，但仍需要多轮重复实验。

### 4.4 当前参数选择

当前保留默认值：

```python
hybrid_candidate_multiplier = 2
hybrid_rrf_k = 60
```

理由：

1. multiplier=2 在当前数据集上取得略好的 Top-1、Top-5 指标。
2. multiplier=1 的 P50 优势很小，尚不足以证明有稳定收益。
3. multiplier=2 保留更多候选，降低某一路召回结果被过早截断的风险。

这不是说 multiplier=2 在所有场景都更好。后续应结合实际延迟目标、数据规模和评估结果再调整，而不是只根据单次实验修改默认参数。

## 5. 指标解释与实验边界

- **Precision@K**：前 K 个结果中相关结果所占比例。当前采用固定 K 作为分母。
- **Recall@K**：标注为相关的内容中，有多少被前 K 个结果找回。
- **MRR**：第一个相关结果排名倒数的平均值，越靠前越好。
- **P50 / P95**：延迟分布的中位数和 95 分位数，反映典型请求和尾部请求耗时。

实验解读需要遵守以下边界：

1. Dense IP、BM25 和 RRF 分数的含义与数值范围不同，不能直接横向比较，也不能将 RRF 分数当成概率。
2. 当前实验没有校准拒答阈值，因此不能据此报告经过阈值判定的 FPR 或可靠的 Abstention Rate。
3. Negative Query 的 Top-1 命中只是诊断信息，不等价于误报率；需要先定义判定阈值和拒答策略。
4. 结论只适用于本轮语料和标注集。评估集虽然已扩充，但仍需要持续补充真实用户问题、同义改写、精确标识符、混合语言和不可回答问题。
5. multiplier=1 与 2 的结果来自两次独立运行。要比较微小延迟差异，应采用交替运行、多轮重复和相同环境控制。

## 6. 后续优化方向

建议按以下顺序推进：

### 6.1 先做检索错误分析

将样本按 Dense / Sparse / Hybrid 的命中情况分组：

- Dense 和 Sparse 都命中：确认 Hybrid 是否保持了相关文档的靠前位置。
- 只有 Dense 命中：分析语义检索提供了哪些关键词检索遗漏的结果。
- 只有 Sparse 命中：分析精确词项匹配带来的收益。
- 两路都未命中：判断是知识库缺少内容、切分不合理，还是 Query 与标注存在问题。
- Hybrid 才命中：检查 RRF 是否真正利用了两路排名互补。

### 6.2 增加分阶段延迟观测

建议分别记录：

1. Query Embedding
2. Dense Milvus Search
3. Sparse Milvus Search
4. RRF Fusion
5. End-to-end Retrieval

Dense 和 Sparse 是并发执行的，因此端到端耗时不能简单通过两路耗时相加得到。每个阶段的计时边界也需要统一，特别要确认 Dense 的内部计时是否包含 Query Embedding。

### 6.3 再决定是否引入 Reranker

在错误分析确认召回仍有明显不足后，再考虑 Cross-Encoder Reranker。Reranker 会增加额外计算和延迟，应通过 Recall@K、MRR、最终排序质量和端到端延迟共同评估，而不是仅凭“更复杂”就默认更好。

## 7. 相关实验文件

- 扩充评估集：`eval/datasets/rag_qa_expanded.jsonl`
- 数据集说明：`eval/datasets/README.md`
- Dense / Sparse / Hybrid 基线报告：`eval/reports/hybrid_retrieval_comparison.md`
- Multiplier = 1 报告：`eval/reports/hybrid_multiplier1.md`
- Multiplier = 2 报告：`eval/reports/hybrid_multiplier2.md`
- Hybrid 参数配置：`app/config.py`
- Hybrid 组装入口：`app/rag/factory.py`
- Hybrid 检索与 RRF：`app/rag/hybrid_retriever.py`
- Hybrid 评估脚本：`scripts/evaluate_hybrid_retrieval.py`

## 8. 阶段性结论

本阶段完成了扩充评估集、Dense / Sparse / Hybrid 对比，以及 Hybrid 候选池参数的对照实验。

当前实验结果表明：Sparse 在这组数据上优于 Dense；Hybrid 在 Sparse 基础上进一步取得小幅质量提升，但增加了检索延迟。candidate multiplier=2 的效果指标略好于 1，因此暂时保留 2 作为默认配置。下一步优先做错误样本分析和分阶段延迟观测，再决定是否进行 Reranker 或更激进的性能优化。
