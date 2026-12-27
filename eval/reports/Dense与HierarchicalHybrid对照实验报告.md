# Dense Retrieval 与 Hierarchical Hybrid Retrieval 对照实验报告

> 目标：在当前扩充后的医疗健康语料上，比较 Dense-only 与 Hybrid / Hierarchical Hybrid 的检索效果；同时检查分块大小、Auto-merging 与检索召回之间的关系。
>
> 实验日期：2026-12-27  
> 代码基线：`refactor/rag-module-consolidation` @ `8ed8556`（含 root merge threshold=0.8 修正）
> 数据：扩充后的 12 篇医疗健康文档 + 修正后的 `eval/datasets/rag_qa.jsonl`（52 条 Query，36 条可回答）
>
> 说明：曾尝试 L3 / 扁平 800 Tokens，但 `BAAI/bge-small-zh-v1.5` 最大输入为 512 Tokens，Dense 会截断；该配置不再作为有效对照。本报告使用 **450 / 64 Tokens**。

## 结论先行

1. **在 450-Token 分块下，Hierarchical Hybrid 明显低于 Hierarchical Dense。** 同一套 L3 叶块上：
   - Recall@5：Dense 86.11% → Hybrid 72.22%（-13.89pp）
   - Recall@3：Dense 80.56% → Hybrid 47.22%（-33.33pp）
   - Recall@1：Dense 41.67% → Hybrid 25.00%（-16.67pp）
   - MRR@5：0.6144 → 0.4102（-0.2042）
   - nDCG@5：0.6775 → 0.4869（-0.1905）
2. **原因是 Auto-merging 过度触发，而不是 BM25 本身没有用。** 450 分块下，52 条 Query 中有 **47 条（90.38%）**发生合并，共替换 **324 个 L3 Leaf**，Leaf 压缩率 **31.15%**。直接 Top-5 的 180 个结果中，**131 个为 L2 父块、49 个为 L3 叶块、0 个为 L1 根节点**；合并主要停留在 L3→L2，多 Leaf 的总结/问答类章节被合并后排名靠前，而评估集按 H2/H3 章节标签匹配，导致 Recall 下降。
3. **Flat Hybrid 有排序收益，但没有 Recall@5 收益。** Flat Dense → Flat Hybrid：Recall@1 38.89% → 52.78%，MRR@5 0.5856 → 0.6560，nDCG@5 0.6556 → 0.7073；但 Recall@3 80.56% → 75.00%，Recall@5 维持 86.11%。
4. **Hierarchical Hybrid 的 Recall@5 也显著低于 Flat Hybrid**（72.22% vs 86.11%），P50 延迟更高（32.42ms vs 10.03ms），平均上下文 Tokens 也更高（2679.8 vs 1392.3）。
5. **核心结论：在当前 450 配置下，“更多召回路径 + 更激进 Auto-merging”没有自动转化为更好的章节级检索。** Dense-only 在当前数据上是更强、更便宜的基线；下一步应优先排查 Auto-merging 阈值、父块评分或评估口径，而不是继续只调 Reranker。

这与上一版 800 配置下的结论不同；800 配置下 Dense 会超出 `bge-small-zh-v1.5` 上下文上限，因此那一版指标不能用于当前结论。

---

## 1. 实验设置

| 项目 | 配置 |
|---|---|
| 语料 | `data/raw/knowledge/`，12 篇中文健康教育文档 + README |
| 评估集 | `eval/datasets/rag_qa.jsonl`，52 条 Query |
| 正样本 | 36 条 |
| 质量指标口径 | 仅在 36 条可回答 Query 上宏平均 |
| Top-K | 1 / 3 / 5 |
| 重复轮数 | 3 轮 |
| Reranker | 关闭 |
| Dense 阈值 | `min_score=None` |
| Embedding | `BAAI/bge-small-zh-v1.5`，512 维，最大输入 512 Tokens |
| Hybrid 融合 | RRF，`candidate_multiplier=2`，`rrf_k=60` |
| Auto-merging 阈值 | L3→L2=0.5，L2→L1=0.8，`min_children=2` |
| 分块 | L2=2000 / L3=450 / overlap=64 Tokens；扁平 450 / 64 Tokens |
| 索引 | Flat Collection = 428 Chunks；Hierarchical L1/L2/L3 = 13/193/322 |

### 1.1 四个对照模式

| 模式 | 使用的索引 | 检索链路 | 是否 Auto-merging |
|---|---|---|---:|
| `flat_dense` | Flat 428 | Dense only | 否 |
| `flat_hybrid` | Flat 428 | Dense + BM25 + RRF | 否 |
| `hierarchical_dense` | Hierarchical L3=322 | Dense only | 否 |
| `hierarchical_hybrid` | Hierarchical L3=322 | Dense + BM25 + RRF | 是，L3→L2→L1 |

`hierarchical_dense` 直接复用 `hierarchical.hybrid.dense_retriever`，因此它和 `hierarchical_hybrid` 的差异只来自 BM25、RRF 与 Auto-merging，而不是 Embedding 模型、切分或索引内容。Flat 与 Hierarchical 之间则同时包含切分结构和检索架构差异。

### 1.2 候选池与延迟口径

- 所有模式都按最终 Top-K=1/3/5 直接检索；没有先取 15 条再做 Reranker。
- Dense-only 直接取 Top-K；Hybrid 内部使用默认的 2 倍候选池；Hierarchical 内部把 Top-K 放大 4 倍作为 Leaf 候选池，再按覆盖率合并。
- 延迟只统计 `retriever.retrieve()`，包含 Query Embedding、Dense / BM25 查询、RRF；分层路径还包含 PostgreSQL ParentStore 读取与 Auto-merging，不包含 LLM 生成与上下文格式化。
- 每个模式先对全部 Query 预热，再测 3 轮；平均上下文 Tokens 使用 `limit_context_by_tokens(max_tokens=10000)` 后统计。

---

## 2. 实验结果

### 2.1 核心指标

原始结果见 [dense_vs_hierarchical_hybrid_medical.json](dense_vs_hierarchical_hybrid_medical.json)，机器生成完整表格见 [dense_vs_hierarchical_hybrid_medical.md](dense_vs_hierarchical_hybrid_medical.md)。

| 检索方案 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | P50 ms | 平均上下文 Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flat_dense` | 38.89% | 77.78% | 86.11% | 0.5856 | 0.6556 | 5.49 | 1312.2 |
| `flat_hybrid` | **52.78%** | 75.00% | 86.11% | **0.6560** | **0.7073** | 10.03 | 1392.3 |
| `hierarchical_dense` | 41.67% | **80.56%** | **86.11%** | 0.6144 | 0.6775 | 5.77 | 1579.2 |
| `hierarchical_hybrid` | 25.00% | 47.22% | 72.22% | 0.4102 | 0.4869 | 32.42 | 2679.8 |

完整 Precision 指标见机器生成的 Markdown / JSON。

### 2.2 关键差分

| 对比（后者 - 前者） | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| `hierarchical_dense` → `hierarchical_hybrid` | -16.67pp | -33.33pp | -13.89pp | -0.2042 | -0.1905 |
| `flat_dense` → `flat_hybrid` | +13.89pp | -2.78pp | 0.00pp | +0.0704 | +0.0518 |
| `flat_hybrid` → `hierarchical_hybrid` | -27.78pp | -27.78pp | -13.89pp | -0.2458 | -0.2204 |

### 2.3 Auto-merging 统计

| 指标 | `hierarchical_hybrid` |
|---|---:|
| 发生合并的 Query | 47 / 52（90.38%） |
| 合并 Parent 总数 | 161 |
| 被 Parent 替代的 L3 Leaf 数 | 324 |
| Leaf 压缩率 | 31.15% |

---

## 3. 结果分析

### 3.1 为什么 Hierarchical Hybrid 明显低于 Dense

- 450-Token L3 叶块数量为 322，比 800 配置更细；Top-5 请求会触发 4 倍 Leaf 候选池（20 条），容易命中同一文档的多个章节。达到 `merge_threshold=0.5` 后，候选被 L2 父块替换；满足 L1 覆盖率时继续替换为 L1 根节点。
- 本评测集按 `H1 > H2 > H3` 章节标签精确匹配。直接 Top-5 的 180 个结果中，131 个是 L2 父块、49 个是 L3 叶块、0 个是 L1 根节点；15 候选池基线中还出现了 3 个 L1 根节点和更多 L2 父块。也就是说，拉低 Recall 的主要是 L3→L2 合并产生的父块，以及它们对总结/问答类章节的排序放大。
- 这不是 BM25 完全没有用：Flat Hybrid 在 Top-1、MRR、nDCG 上优于 Flat Dense。问题在于分层路径的 Auto-merging 把召回结果转换成了更粗的粒度，和当前评估标签发生了冲突。

### 3.2 这是分块配置带来的变化

- 在 800 配置下，Hierarchical Hybrid 的 Recall@5 曾达到 94.44%，但该配置超出了 BGE-small 的 512 上下文上限，Dense 会截断，不能作为有效结论。
- 450 配置下，Auto-merging 触发率从 26.92%（800 直接 Top-5 实验）上升到 90.38%，Recall@5 下降到 72.22%。
- 这说明当前 Auto-merging 的触发条件对 Chunk 粒度非常敏感。要同时保持 450 的模型正确性和较好的检索效果，需要进一步做单因素实验，例如：
  - 只做 L3→L2，不默认合并到 L1；
  - 提高 L2→L1 的合并阈值或单独设置阈值；
  - 将父块作为上下文补充而非直接替换子块；
  - 在评估中明确“返回到父块时是否算命中”。

### 3.3 与本仓库 Reranker 报告的口径差异

本次实验按最终 Top-K=5 直接检索，而 `eval/reports/Reranker重排序实验报告.md` 中的 RRF 基线是为了给 Reranker 准备候选池，先取 15 条再截断到 Top-5；两者不能直接对比。一个可观察到的差异是：Reranker 报告中分层 RRF 的 Recall@5 为 50.00%，而本次直接 Top-5 的 Hierarchical Hybrid 为 72.22%。这一差距主要来自候选池大小和 Auto-merging 触发次数的变化。

### 3.4 延迟与上下文成本

- Flat Dense：P50 5.49ms，平均上下文 1312.2 Tokens。
- Flat Hybrid：P50 10.03ms，平均上下文 1392.3 Tokens。
- Hierarchical Dense：P50 5.77ms，平均上下文 1579.2 Tokens。
- Hierarchical Hybrid：P50 32.42ms，平均上下文 2679.8 Tokens。

Hierarchical Hybrid 的 P50 约为 Hierarchical Dense 的 6.1 倍；高延迟主要来自 ParentStore 与 Auto-merging，以及 Hybrid 的双路召回。上下文 Token 也明显更高，但并没有在当前评测中得到 Recall 回报。

---

## 4. 可写入简历的表述建议

基于本次可以复现的对照，建议使用更准确的描述：

> 在 12 篇医疗健康教育文档、52 条 Query、450-Token 分块上对比 Dense-only 与 Hybrid / Hierarchical Hybrid：Flat 路径 Hybrid 将 Recall@1 从 38.89% 提升到 52.78%，MRR@5 从 0.5856 提升到 0.6560；但 Hierarchical Hybrid 因 Auto-merging 过度触发（47/52 条 Query）导致章节级 Recall@5 降至 72.22%，低于 Hierarchical Dense 的 86.11%。该对照说明了父块合并策略与评估粒度之间的冲突，以及分层检索的延迟成本。

如果简历要强调 Reranker，请同时说明 450 配置下的真实结果：分层路径 Recall@5 50.00% → 83.33%，扁平路径 88.89% → 88.89%；不要使用没有配置来源的 `65.3% → 92.1%`。

---

## 5. 复现方式

```powershell
$env:VECTOR_STORE_BACKEND = 'milvus'
$env:MILVUS_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_450'
$env:MILVUS_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_450_sparse'
$env:MILVUS_HIERARCHICAL_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_450'
$env:MILVUS_HIERARCHICAL_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_450_sparse'
$env:POSTGRES_DSN = 'postgresql://kb_pa:kb_pa_dev_password@localhost:5432/kb_pa_rerank_exp_450'

uv run python -m scripts.compare_dense_hybrid_paths `
  --dataset eval/datasets/rag_qa.jsonl `
  --top-k 1 3 5 `
  --repeats 3
```

---

## 6. 局限

- 评估集只有 52 条 Query（36 条正样本），单次对照结果统计波动较大。
- 本次关闭了 Reranker；分层 Reranker 的独立结果见 `eval/reports/Reranker重排序实验报告.md`。
- 扁平与分层使用不同的切分结构；只有 `flat_dense ↔ flat_hybrid` 和 `hierarchical_dense ↔ hierarchical_hybrid` 是同切分结构下的对照。
- 本次 `min_score=None`，负样本全部返回候选（False Positive Rate=100%），因此本次没有评估拒答阈值；拒答应单独做阈值实验。
- 450 Token 位于 BGE-small 512 上限内；曾尝试 800 Token 导致 Dense 截断，相关指标已废弃。
- Auto-merging 的阈值和父块评分尚未做系统调参；本报告只记录当前默认行为。
- 延迟只包含检索链路，不包含 LLM 生成、网络请求和上下文格式化时间。

---

## 7. 产物

- [dense_vs_hierarchical_hybrid_medical.json](dense_vs_hierarchical_hybrid_medical.json)：逐 Query 结果、指标、延迟、上下文 Token、Auto-merging 明细。
- [dense_vs_hierarchical_hybrid_medical.md](dense_vs_hierarchical_hybrid_medical.md)：机器生成的完整指标表。
- [Reranker重排序实验报告.md](Reranker重排序实验报告.md)：450 配置下的 Reranker 对照。
