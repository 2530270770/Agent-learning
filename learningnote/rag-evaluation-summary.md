# RAG Retrieval Evaluation 阶段总结

> 项目：Agent-learning  
> 分支：`refactor/langchain-clean-architecture`  
> 记录范围：当前已完成的 Dense / Sparse / Hybrid Retrieval、候选池参数、Query Embedding Cache，以及 FAISS → Milvus 一致性验证。  
> 本文汇总仓库中已经生成的评测报告，不代表重新运行了实验。

## 1. 评测目标

本轮评测主要回答五个问题：

1. 当前 Dense Retrieval 的基础检索质量如何，阈值过滤会带来什么影响？
2. 从 FAISS 迁移到 Milvus 后，Dense Top-K 检索结果是否保持一致？
3. BM25 Sparse Retrieval 与 Dense Retrieval 结合后，是否能改善召回和排序？
4. Hybrid Retrieval 每路应该召回多少候选，才能平衡质量和延迟？
5. Query Embedding Cache 对检索耗时能带来多大改善？

本轮评测聚焦检索阶段，不把 LLM 生成耗时或最终答案正确率混入检索指标。

## 2. 实验数据与系统配置

### 2.1 当前知识库

| 项目 | 配置 |
|---|---|
| 知识库目录 | `data/raw/knowledge` |
| 文档数量 | 111 files |
| Dense 模型 | `BAAI/bge-small-zh-v1.5` |
| Embedding 维度 | 512 |
| Dense 后端 | Milvus |
| Dense Collection | `knowledge_chunks` |
| Sparse Collection | `knowledge_chunks_sparse` |
| Dense Metric | IP |
| Hybrid 融合 | Reciprocal Rank Fusion（RRF） |
| RRF 常用参数 | `k=60` |
| 最终 Top-K | 1 / 3 / 5 |

当前 Dense 向量经过 L2 归一化，因此使用 Inner Product（IP）计算时，其排序等价于 Cosine Similarity。BM25 分数与 Dense IP 分数不在同一尺度上，所以 Hybrid 使用基于排名的 RRF，而不是直接相加原始分数。

### 2.2 两套评测数据集

| 数据集 | Query 数量 | 正样本 | 负样本 | 用途 |
|---|---:|---:|---:|---|
| `rag_qa.jsonl` | 52 | 32 | 20 | Dense 基线、FAISS/Milvus 对比、Dense/Sparse/Hybrid 对比 |
| `rag_qa_expanded.jsonl` | 143 | 95 | 48 | Candidate Multiplier、Embedding Cache 等扩展实验 |

知识库 SHA256：`c309d3484ea46e381387ee7d1ad17f44a25bc7c6cf72828f0e8b9e7bd2b07852`

注意：52 条与 143 条实验使用不同评测集，指标不能不加区分地横向比较。报告记录了数据集和知识库指纹，后续复现实验时应保持数据一致。

---

## 3. Dense Retrieval 基线与阈值实验

原始 Dense 基线使用 FAISS `IndexFlatIP`，数据集为 52 条 Query。

### 3.1 不同阈值下的结果

| min_score | Precision@1 | Recall@1 | MRR@1 | Empty Rate | Negative FPR | Abstention |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.9375 | 0.9219 | 0.9375 | 0.0000 | 1.0000 | 0.0000 |
| 0.2 | 0.9375 | 0.9219 | 0.9375 | 0.0000 | 1.0000 | 0.0000 |
| 0.3 | 0.9375 | 0.9219 | 0.9375 | 0.0000 | 1.0000 | 0.0000 |
| 0.4 | 0.9375 | 0.9219 | 0.9375 | 0.0000 | 1.0000 | 0.0000 |
| 0.5 | 0.9062 | 0.8906 | 0.9062 | 0.0312 | 0.6500 | 0.3500 |
| 0.6 | 0.8125 | 0.7969 | 0.8125 | 0.1250 | 0.1500 | 0.8500 |
| 0.7 | 0.5000 | 0.5000 | 0.5000 | 0.4688 | 0.0000 | 1.0000 |

### 3.2 结论

- 阈值从 0.0 提高到 0.4 时，这组数据上的检索结果没有变化，说明这些阈值没有过滤掉候选。
- 阈值 0.6 时，负样本 FPR 降到 0.15，但正样本 Recall@1 也从 0.9219 降到 0.7969。
- 阈值 0.7 时，负样本全部被拒绝，但正样本 Recall@1 只有 0.5，说明单纯提高阈值会造成明显漏召回。
- 这组实验说明“拒答率”和“召回率”存在权衡，不能只追求低 FPR。

这次阈值实验属于早期 FAISS Dense 基线，不应把其中的 IP 相似度阈值直接搬到 BM25 或 RRF 上。Dense、BM25、RRF 分数语义不同，RRF 分数也不是概率。

---

## 4. FAISS 与 Milvus Dense 检索一致性

使用同一套 52 条 Query、同一 Embedding 模型和 IP 度量，对比 FAISS 与 Milvus 的 Top-5 结果。

| 指标 | 结果 |
|---|---:|
| Query 数量 | 52 |
| Top-K | 5 |
| Embedding | BGE-small-zh-v1.5 |
| Dimension | 512 |
| Metric | IP |
| 平均 Top-5 Chunk ID 重合率 | 1.0000 |

### 结论

在这次记录的 52 条 Query 上，FAISS 和 Milvus 的 Top-5 Chunk ID 完全一致。这说明在当前数据、向量和检索配置下，Dense 检索从 FAISS 迁移到 Milvus 后保持了结果一致性。

这项实验验证的是检索结果一致性，不代表两个系统在所有数据规模、索引类型、并发量和硬件条件下性能相同。

---

## 5. Dense、Sparse、Hybrid Retrieval 对比

该实验使用 52 条 Query（32 条可回答、20 条不可回答），每种模式重复 3 轮。Dense 和 Sparse 分别独立检索，Hybrid 并发执行两路检索，再使用 RRF 融合。

### 5.1 检索质量

| 模式 | K | Precision@K | Recall@K | MRR |
|---|---:|---:|---:|---:|
| Dense | 1 | 0.8750 | 0.8594 | 0.8750 |
| Sparse | 1 | 0.8125 | 0.7969 | 0.8125 |
| Hybrid | 1 | **0.9062** | **0.8906** | **0.9062** |
| Dense | 3 | 0.3438 | 1.0000 | 0.9375 |
| Sparse | 3 | 0.3438 | 1.0000 | 0.9062 |
| Hybrid | 3 | 0.3438 | 1.0000 | **0.9531** |
| Dense | 5 | 0.2063 | 1.0000 | 0.9375 |
| Sparse | 5 | 0.2063 | 1.0000 | 0.9062 |
| Hybrid | 5 | 0.2063 | 1.0000 | **0.9531** |

### 5.2 检索延迟

| 模式 | P50 | P95 |
|---|---:|---:|
| Dense | 4.21 ms | 17.77 ms |
| Sparse | 4.66 ms | 5.57 ms |
| Hybrid | 7.12 ms | 8.17 ms |

延迟包含检索调用（Embedding、Milvus 查询和 RRF），不包含 LLM 生成。每种模式的预热请求不计入测量。

### 5.3 Candidate Pool 统计

| 指标 | 平均值 | 最小值 | 最大值 |
|---|---:|---:|---:|
| Dense candidates | 10.00 | 10 | 10 |
| Sparse candidates | 10.00 | 10 | 10 |
| RRF 去重后候选数 | 15.90 | 12 | 20 |
| Dense / Sparse 重合数 | 4.10 | 0 | 8 |

重合数计算方式：

`overlap = dense_count + sparse_count - unique_union_count`

### 5.4 结论

- 在 K=1 时，Hybrid 相比 Dense 的 Recall 和 MRR 均提升 0.0312（约 3.125 个百分点）。
- 在 K=3 和 K=5 时，三种方式的 Recall 都达到 1.0；Hybrid 的 MRR 比 Dense 高 0.0156。
- Hybrid P50 为 7.12 ms，高于单路检索，但仍处于毫秒级；这是两路检索与融合带来的额外成本。
- Dense 与 Sparse 平均有 4.10 个候选重合，说明两路结果既有交集，也提供了一定互补信息。
- 对当前数据集而言，Hybrid 在排序质量上取得了较好的结果，但这不等于在所有语料和 Query 分布下都一定优于 Dense。

---

## 6. Hybrid Candidate Multiplier 实验

在扩展数据集 143 条 Query 上，测试每路候选数量系数：

`candidate_k = final_top_k * candidate_multiplier`

RRF 的 `k=60`，最终 Top-K 为 1 / 3 / 5，重复 3 轮。该实验在计时前预热并填充 Query Embedding Cache，因此延迟反映的是 warm-cache steady-state 检索，不应与未启用缓存的冷启动延迟直接比较。

### 6.1 实验结果

| Multiplier | K | Precision@K | Recall@K | MRR | P50 ms | P95 ms | 每路候选数（K=5） | Unique Union（K=5） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.7579 | 0.7526 | 0.7579 | 7.32 | 9.73 | 5 | 8.06 |
| 1 | 3 | 0.3158 | 0.9368 | 0.8368 | 7.32 | 9.73 | 5 | 8.06 |
| 1 | 5 | 0.1916 | 0.9474 | 0.8389 | 7.32 | 9.73 | 5 | 8.06 |
| 2 | 1 | 0.7684 | 0.7632 | 0.7684 | 7.02 | 8.60 | 10 | 16.37 |
| 2 | 3 | 0.3158 | 0.9368 | 0.8404 | 7.02 | 8.60 | 10 | 16.37 |
| 2 | 5 | 0.1937 | 0.9579 | 0.8446 | 7.02 | 8.60 | 10 | 16.37 |
| 3 | 1 | 0.7789 | 0.7737 | 0.7789 | 7.70 | 9.25 | 15 | 24.92 |
| 3 | 3 | 0.3193 | 0.9474 | 0.8509 | 7.70 | 9.25 | 15 | 24.92 |
| 3 | 5 | 0.1937 | 0.9579 | 0.8530 | 7.70 | 9.25 | 15 | 24.92 |

### 6.2 结论与当前选择

- Multiplier=1 候选池最小，但 K=1 的 Recall/MRR 比 multiplier=2 低约 0.0105。
- Multiplier=3 在 K=1 和 K=3 上进一步提高约 0.0105 的 Recall/MRR；K=5 的 Recall 与 multiplier=2 持平。
- Multiplier=3 的 P50 比 multiplier=2 高约 0.68 ms，且候选池从每路 10 个增加到 15 个。
- 当前采用 multiplier=2 作为质量、候选规模和延迟之间的折中值。没有证据表明必须继续为这一个参数反复调优。

---

## 7. Query Embedding Cache 实验

实验数据集为 143 条 Query，143 条互不重复；Cache 容量为 512，重复测量 3 轮。

- Cache Off：容量设为 0。
- Cold：清空缓存后，第一次处理每条 Query。
- Warm：在计时前预加载所有 Query Embedding，再测量重复请求。
- Cache 只缓存 Query Embedding，不缓存 Milvus 检索结果，也不会跳过 Sparse Search、Dense Search 或 RRF。

### 7.1 Embedding-only 延迟

| 模式 | Samples | Mean | P50 | P95 | Hits |
|---|---:|---:|---:|---:|---:|
| Cache Off | 429 | 11.936 ms | 11.756 ms | 13.852 ms | 0 |
| Cache Cold | 143 | 11.512 ms | 11.585 ms | 12.543 ms | 0 |
| Cache Warm | 429 | — | **0.003 ms** | 0.004 ms | 429 |

Warm Cache 下 Embedding 阶段的 P50 相比 Cache Off 降低约 99.97%。

### 7.2 Hybrid Retrieval 端到端检索延迟

| 模式 | Samples | Mean | P50 | P95 | Hits |
|---|---:|---:|---:|---:|---:|
| Cache Off | 429 | 30.601 ms | 29.282 ms | 37.555 ms | 0 |
| Cache Cold | 143 | 31.139 ms | 29.206 ms | 38.796 ms | 0 |
| Cache Warm | 429 | 7.445 ms | **7.238 ms** | 8.932 ms | 429 |

Warm Cache 下，Hybrid Retrieval 的 P50 相比 Cache Off 降低约 **75.28%**。

### 7.3 结论

- Query Embedding Cache 对重复 Query 的收益明显，Warm Cache 的 Embedding 命中耗时约 0.003 ms。
- 由于 Dense Embedding 不必重复计算，端到端检索 P50 从 29.282 ms 降到 7.238 ms。
- Cold Cache 与 Cache Off 的整体延迟接近，说明缓存主要优化重复请求，不会让第一次请求凭空变快。
- 75.28% 是检索阶段的 P50 降幅，不是 Agent + LLM 完整响应的端到端降幅。
- 当前 143 条 Query 都不重复，因此 Warm 阶段是刻意构造的重复查询场景；真实收益取决于线上 Query 重复率、缓存容量和进程生命周期。

---

## 8. 综合结论

本轮评测可以得出以下工程结论：

1. **Dense 后端迁移完成验证**：当前 52 条 Query 的 FAISS 与 Milvus Top-5 Chunk ID 重合率为 100%。
2. **Hybrid Retrieval 有实际收益**：在 52 条对比集上，K=1 的 Recall 和 MRR 相比 Dense 各提高约 3.125 个百分点；K=3 / 5 的 MRR 也有小幅改善。
3. **RRF 解决了异构分数融合问题**：Dense IP 与 BM25 分数不直接比较，而是按排名融合。
4. **Candidate Multiplier=2 是合理默认值**：Multiplier=3 有小幅质量收益，但需要更多候选和更高延迟；当前没有必要继续追求微小增益。
5. **Embedding Cache 对重复查询有效**：在构造的 Warm Cache 场景下，Hybrid Retrieval P50 降低约 75.28%。
6. **评测范围已经足以支持进入下一阶段**：当前已验证检索质量、后端一致性、候选规模和缓存收益。

## 9. 实验边界与尚未覆盖内容

本轮结果不能被解释为整个 RAG Agent 已经达到同等质量：

- 评测主要衡量检索结果是否命中标注相关章节，不代表 LLM 最终回答一定正确。
- 当前没有系统评估答案忠实度、引用正确率、幻觉率和答案完整性。
- Dense 阈值实验来自早期 FAISS 基线；不能把该阈值直接用于 BM25 或 RRF。
- Candidate Multiplier 与 Cache Benchmark 使用扩展数据集和 Warm Cache 计时条件；不可与其他实验的冷启动延迟直接横向比较。
- 当前结论受 111 个知识文件和评测集分布约束，不代表对任意领域知识库都成立。
- 当前没有将 LLM 生成耗时、Agent Tool 调用耗时纳入检索 P50/P95。

这些是下一阶段 RAG 后处理与答案生成需要验证的内容，不构成继续阻塞当前检索阶段的理由。

## 10. 本阶段结束标准

当前 Retrieval 阶段到此收尾，不再将继续增加检索算法、反复调参或扩充同类 Benchmark 作为进入下一阶段的前置条件。

下一阶段开始实现：

1. Context Builder：把检索候选整理为结构化上下文。
2. Context Compression：控制上下文长度并减少冗余。
3. Grounded Generation：要求模型基于证据回答，证据不足时明确说明。
4. Citation / Source：回答能够回溯到知识库文件和 Chunk 来源。

## 11. 原始评测报告

详细原始数据与逐 Query 记录保留在 `eval/reports/`：

- [Dense Retrieval Baseline](../eval/reports/dense_baseline.md)
- [FAISS / Milvus Comparison](../eval/reports/faiss_milvus_comparison.json)
- [Dense / Sparse / Hybrid Comparison](../eval/reports/hybrid_retrieval_comparison.md)
- [Hybrid Candidate Multiplier Benchmark](../eval/reports/hybrid_candidate_benchmark.md)
- [Query Embedding Cache Benchmark](../eval/reports/query_embedding_cache_benchmark.md)

对应评测脚本包括：

- `scripts.evaluate_hybrid_retrieval`
- `scripts.benchmark_hybrid_candidates`
- `scripts.benchmark_query_embedding_cache`

> 说明：本文为对已提交评测结果的汇总和解释；没有重新执行评测命令，也没有声称这些实验在本次报告生成过程中重新通过。
