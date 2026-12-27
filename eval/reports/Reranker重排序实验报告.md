# Reranker 重排序离线实验报告

> 实验目标：在扩充后的医疗健康知识库上复核“候选池扩展 + Cross-Encoder 二阶段精排”的效果，并继续核对简历中的 **“Recall@5 从 65.3% 提升至 92.1%”** 是否能在当前仓库复现。
>
> 实验日期：2026-12-27  
> 代码基线：`refactor/rag-module-consolidation` @ `8230151`（本轮回退分块前 HEAD）
> 数据：扩充后的 12 篇医疗健康文档 + 修正后的 `eval/datasets/rag_qa.jsonl`
>
> 说明：曾尝试将 L3 / 扁平分块上限调到 800 Tokens；由于 `BAAI/bge-small-zh-v1.5` 最大输入为 512 Tokens，该配置会导致 Dense 静默截断，因此已回退到 **450 / 64 Tokens**，并重新构建索引、重跑本报告。800 配置下的指标不再作为有效对照。

## 结论先行

1. **目标数字仍未复现。** 在扩充后的语料、450-Token 分块下，分层 Hybrid 的 RRF 基线 Recall@5 为 **25.00%**，加入 Cross-Encoder 后为 **52.78%**；扁平路径为 **88.89% → 88.89%**。当前结果中不存在“Recall@5 从 65.3% 提升到 92.1%”这一组数字。
2. **分层路径上 Reranker 有较大提升，但绝对值仍低。**
   - Recall@1：13.89% → 27.78%（+13.89pp）
   - Recall@3：13.89% → 50.00%（+36.11pp）
   - Recall@5：25.00% → 52.78%（+27.78pp）
   - MRR@5：0.1639 → 0.3819（+0.2181）
   - nDCG@5：0.1843 → 0.4190（+0.2347）
3. **扁平路径上 Reranker 没有提升，反而小幅下降。** Recall@1 从 52.78% 降到 50.00%，Recall@3 从 80.56% 降到 77.78%，Recall@5 保持 88.89%，MRR@5 从 0.6722 降到 0.6481。
4. **450-Token 配置暴露出 Auto-merging 过度触发的问题。** 在 Dense vs Hybrid 对照中，450 分块下 52 条 Query 有 47 条发生合并，共替换 324 个 L3 Leaf（Leaf 压缩率 31.15%）；大量 L1 文档根节点进入候选，而本评测集按 H2/H3 章节标签匹配，导致分层路径得分偏低。详见 `eval/reports/Dense与HierarchicalHybrid对照实验报告.md`。
5. **延迟成本明确。** 分层路径 P50 从 71.58ms 增加到 1281.66ms，扁平路径从 14.19ms 增加到 648.87ms；包含检索与精排，不包含 LLM 生成。

因此，本报告同时记录了 450 配置下的真实实验结果、复现命令和局限说明。如果要在简历中使用 `65.3% → 92.1%`，仍需要补充该数字对应的原始评测集、索引配置和报告；当前仓库资料不支持该表述。

---

## 1. 实验设置

### 1.1 知识库与数据

| 项目 | 配置 |
|---|---|
| 语料 | `data/raw/knowledge/`，12 篇中文健康教育文档 + 目录说明 README，共 13 个 Markdown 文件 |
| 12 篇文档总字符数 | 89,785（平均每篇约 7,482 字符） |
| 评估集 | `eval/datasets/rag_qa.jsonl`，52 条 Query |
| 正样本 | 36 条，覆盖 12 篇文档 |
| 负样本 | 16 条（8 条医疗近领域 + 8 条领域外） |
| 评估集 SHA256 | `da53d9b2c80c8c6b5294c3283f31bc73614c7867da6667e0fed50d8579547c59` |
| 质量指标口径 | 仅在 36 条可回答 Query 上做宏平均 |
| 负样本口径 | 本脚本只做延迟采集；Recall / MRR / nDCG 不包含负样本 |
| 标签层级 | 来源路径 + Markdown 标题路径（`H1 > H2 > H3`） |

#### 语料扩充说明

本次将 12 篇医疗文档从扩充前约 25,632 字符（平均约 2,136 字符/篇）扩充到 89,785 字符（平均约 7,482 字符/篇），内容约增加 3.5 倍；原有章节标题、层级和参考来源均保持不变，新增内容主要分布在常见原因、观察线索、居家处理、就医时机和补充知识等小节。

扩充前后的检索块统计如下（包含目录 README，共 13 篇；两组均使用 450 / 64 Tokens）：

| 统计项 | 扩充前（450 Tokens） | 扩充后（450 Tokens） |
|---|---:|---:|
| L1 文档根节点 | 13 | 13 |
| L2 父块 | 186 | 193 |
| L3 叶子块 | 186 | 322 |
| L3 平均 / 中位 Token | 152.0 / 142.0 | 283.4 / 332.0 |
| 扁平 Chunk 数 | 206 | 428 |
| 扁平平均 / 中位 Token | 141.9 / 134.0 | 234.0 / 238.0 |

#### 数据修复说明

实验前发现 `rag_qa.jsonl` 中有 12 条正样本的 `section` 标签缺少中间 Markdown 层级。例如：

```text
标签：刷牙时牙龈出血：常见原因、处理方法与就医信号 > 1. 牙菌斑相关牙龈炎
实际：刷牙时牙龈出血：常见原因、处理方法与就医信号 > 常见原因 > 1. 牙菌斑相关牙龈炎
```

`load_dataset()` 会校验标题路径必须存在于来源文件中，因此这些标签会导致评估无法运行。本次已将 12 条标签补齐为完整的标题层级路径，然后重新运行实验。修正后 `load_dataset()` 校验通过；文档扩充没有改变任何既有标题路径，因此标签仍然有效。

### 1.2 索引配置

本次实验使用独立的 Milvus Collection 和独立的 PostgreSQL 数据库，避免覆盖主库中已有的分层索引。

| 项目 | 分层主实验 | 扁平补充实验 |
|---|---|---|
| Dense Collection | `knowledge_chunks_rerank_medical_450` | `knowledge_chunks_rerank_medical_flat_450` |
| Sparse Collection | `knowledge_chunks_rerank_medical_450_sparse` | `knowledge_chunks_rerank_medical_flat_450_sparse` |
| ParentStore | PostgreSQL `kb_pa_rerank_exp_450` | 不涉及 |
| 分层 Chunk 数 | L1=13，L2=193，L3=322 | — |
| 扁平 Chunk 数 | — | 428 |
| 分块参数 | L2=2000 Tokens，L3=450 Tokens，重叠 64 Tokens | 450 Tokens，重叠 64 Tokens |
| Embedding | `BAAI/bge-small-zh-v1.5`，512 维，L2 归一化 | 同左 |
| Dense / Sparse 融合 | RRF，`rrf_k=60` | 同左 |
| Dense 阈值 | `min_score=None`（不使用阈值过滤） | 同左 |
| Reranker | `BAAI/bge-reranker-v2-m3`，`candidate_multiplier=3` | 同左 |
| Top-K | 1 / 3 / 5 | 1 / 3 / 5 |
| 重复次数 | 3 轮 | 3 轮 |

### 1.3 候选池与二阶段精排

实验比较的是**同一个 RRF 候选池**在精排前后的效果：

- 最终返回 `top_k=5`。
- Reranker 的 `candidate_multiplier=3`，即先从 RRF 取 15 个候选，再由 Cross-Encoder 精排后取前 5。
- 分层路径内部还会把 L3 叶子候选池放大到 `15 × 4 = 60`，再执行 L3 → L2 → L1 Auto-merging。
- 两条路径的基线都是从同一个 RRF 候选池取前 5 条；区别只在于最终 Top-5 由 RRF 排序还是由 Cross-Encoder 重新排序。

### 1.4 运行环境

- Python 3.14 + uv
- Milvus Standalone 2.6.27
- PostgreSQL 17
- PyTorch 2.15.0+cu132，CUDA 可用
- GPU：NVIDIA GeForce RTX 3060 Laptop GPU
- Reranker：`batch_size=2`，`max_length=1024`，`device=cuda`
- 延迟统计：包含 Dense、BM25、RRF 与 Cross-Encoder 打分，分层路径还包含 Auto-merging 与 ParentStore 访问；**不包含 LLM 生成**。所有 Query 预热后测量，首次预热请求不计入延迟。

---

## 2. 实验结果

### 2.1 主实验：Hierarchical Hybrid（Agent 默认路径）

原始结果文件：[reranker_medical_hierarchical.json](reranker_medical_hierarchical.json)  
机器生成表格：[reranker_medical_hierarchical.md](reranker_medical_hierarchical.md)

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| RRF | 1 | 0.1389 | 0.1389 | 0.1389 | 0.1389 | 71.58 | 85.98 |
| RRF | 3 | 0.0463 | 0.1389 | 0.1389 | 0.1389 | 71.58 | 85.98 |
| RRF | 5 | 0.0500 | 0.2500 | 0.1639 | 0.1843 | 71.58 | 85.98 |
| RRF + Reranker | 1 | **0.2778** | **0.2778** | **0.2778** | **0.2778** | 1281.66 | 1475.80 |
| RRF + Reranker | 3 | **0.1667** | **0.5000** | **0.3750** | **0.4071** | 1281.66 | 1475.80 |
| RRF + Reranker | 5 | **0.1056** | **0.5278** | **0.3819** | **0.4190** | 1281.66 | 1475.80 |

相对 RRF 的变化：

| 指标 | K=1 | K=3 | K=5 |
|---|---:|---:|---:|
| Recall | +0.1389 | +0.3611 | +0.2778 |
| Precision | +0.1389 | +0.1204 | +0.0556 |
| MRR | +0.1389 | +0.2361 | +0.2181 |
| nDCG | +0.1389 | +0.2682 | +0.2347 |

### 2.2 补充实验：Flat Hybrid

原始结果文件：[reranker_medical_flat.json](reranker_medical_flat.json)  
机器生成表格：[reranker_medical_flat.md](reranker_medical_flat.md)

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| RRF | 1 | 0.5278 | 0.5278 | 0.5278 | 0.5278 | 14.19 | 23.64 |
| RRF | 3 | 0.2685 | 0.8056 | 0.6528 | 0.6921 | 14.19 | 23.64 |
| RRF | 5 | 0.1778 | 0.8889 | 0.6722 | 0.7268 | 14.19 | 23.64 |
| RRF + Reranker | 1 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 648.87 | 721.71 |
| RRF + Reranker | 3 | 0.2593 | 0.7778 | 0.6204 | 0.6607 | 648.87 | 721.71 |
| RRF + Reranker | 5 | 0.1778 | 0.8889 | 0.6481 | 0.7086 | 648.87 | 721.71 |

Flat 路径上 Reranker 没有提升：Recall@1、Recall@3、MRR、nDCG 均下降，Recall@5 不变。这与上一版 800 配置下的结果明显不同，说明**分块粒度会改变 Reranker 的效果**。

### 2.3 延迟汇总

| 路径 | 模式 | P50 ms | P95 ms | 平均 ms |
|---|---|---:|---:|---:|
| Hierarchical | RRF | 71.58 | 85.98 | 72.57 |
| Hierarchical | RRF + Reranker | 1281.66 | 1475.80 | 1284.53 |
| Flat | RRF | 14.19 | 23.64 | 15.07 |
| Flat | RRF + Reranker | 648.87 | 721.71 | 653.06 |

延迟样本为 52 条 Query × 3 轮 = 156 次；P50/P95 的原始样本见 JSON 报告。GPU 型号、batch size、模型版本以及候选 Chunk 长度都会影响绝对延迟，报告中的数值只作为本机、本配置下的相对比较。

---

## 3. 结果分析

### 3.1 为什么仍未出现 65.3% → 92.1%

在当前扩充语料、450-Token 分块和现有评估口径下：

- 分层路径 RRF 基线 Recall@5 为 25.00%，Reranker 后为 52.78%；
- 扁平路径 RRF 基线 Recall@5 为 88.89%，Reranker 后仍为 88.89%；
- Reranker 只在已有候选池内重新排序，Recall@5 的上限仍由候选池的召回决定；当前分层候选池在若干 Query 上被 Auto-merging 替换为 L1 根节点，导致章节级标签无法直接匹配。

因此，**“Recall@5 从 65.3% 提升到 92.1%”在当前数据、当前代码、当前分块配置下仍无法复现**。这组数字可能来自另一份评测集、不同的索引/分块配置，或不同的指标口径；需要原始数据与配置才能进一步核对。本次没有为了目标数字修改标签或指标口径。

### 3.2 分层路径：Reranker 有提升，但受 Auto-merging 影响

- Reranker 将分层路径的 Recall@5 从 25.00% 提升到 52.78%，Recall@3 从 13.89% 提升到 50.00%，MRR@5 从 0.1639 提升到 0.3819，说明它确实改善了候选内的排序。
- 但绝对值仍然偏低。在 `Dense与HierarchicalHybrid对照实验报告.md` 中，450 分块下直接 Top-5 的 `hierarchical_hybrid` Recall@5 为 72.22%，`hierarchical_dense` 为 86.11%；本报告的 RRF 基线使用 15 条候选池，Auto-merging 更容易触发，因此基线更低。
- 450 分块下 Auto-merging 触发率很高：在直接 Top-5 对照中曾观察到 47/52 条 Query 发生合并、161 个 Parent、324 个 L3 Leaf 被替换（Leaf 压缩率 31.15%）。当候选被替换为 L1 文档根节点时，H2/H3 章节标签不会直接命中，因此分层路径的章节级 Recall 会被显著拉低。
- **因此，当前的重点不应只是继续调 Reranker 候选倍数，而是排查 Auto-merging 阈值或评估口径。**

### 3.3 扁平路径：Reranker 在 450 配置下没有提升

- Flat RRF 的 Recall@5 已经是 88.89%；Reranker 后仍为 88.89%。
- Recall@1 从 52.78% 降到 50.00%，Recall@3 从 80.56% 降到 77.78%，MRR@5 从 0.6722 降到 0.6481。
- 这说明 Reranker 并非对所有路径、所有分块配置都单调有效；当前 450 配置下，扁平路径的候选排序已经比较好，Cross-Encoder 反而把部分相关结果往后排。
- 这也是简历表述需要谨慎的原因：同一个项目、不同配置下，Reranker 的效果可能从“明显提升”变成“无提升甚至下降”。

### 3.4 延迟与候选池扩展

- 候选池从最终 5 条扩展到 15 条进行精排，Cross-Encoder 的成本明显高于 RRF 检索。
- 分层路径 P50 从 71.58ms 增加到 1281.66ms，增加约 1210.08ms；扁平路径 P50 从 14.19ms 增加到 648.87ms，增加约 634.68ms。
- 如果生产环境更看重延迟，可以通过 `RERANKER_ENABLED=false` 关闭精排，或降低 `RERANKER_CANDIDATE_MULTIPLIER`；当前项目的默认候选倍数为 3。

---

## 4. 可写入简历的表述建议

当前最稳妥的写法是只写可复现的指标，并明确分块与路径：

> 在 12 篇医疗健康教育文档、52 条 Query、450-Token 分块（位于 `bge-small-zh-v1.5` 的 512 Token 上限内）上，对 RRF 与 RRF + Cross-Encoder 做离线对照：分层路径 Reranker 将 Recall@1 从 13.89% 提升到 27.78%，Recall@5 从 25.00% 提升到 52.78%，MRR@5 从 0.1639 提升到 0.3819；扁平路径 Recall@5 为 88.89% → 88.89%，未观察到提升。

如果面试中要强调效果，建议同时说明：

- 当前 450 分块下 Auto-merging 触发率过高（47/52 条 Query），会把分层候选提升为 L1 根节点，影响章节级指标；
- 扁平路径在当前配置下 Reranker 没有提升；
- 原来的 `65.3% → 92.1%` 在当前仓库没有找到对应配置，不建议继续使用。

历史技术语料上的 `eval/reports/reranker_comparison.md` 仍可复现：

- Recall@3：83.16% → 91.58%
- Recall@5：95.79% → 95.79%
- MRR@5：0.6751 → 0.8328

这与 65.3% → 92.1% 也不一致。

---

## 5. 复现方式

### 5.1 构建隔离索引

本次实验使用独立的 Collection 与数据库，不修改主索引：

```powershell
# 分层索引（主实验；当前默认参数为 2000/450/64）
$env:MILVUS_HIERARCHICAL_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_450'
$env:MILVUS_HIERARCHICAL_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_450_sparse'
$env:POSTGRES_DSN = 'postgresql://kb_pa:kb_pa_dev_password@localhost:5432/kb_pa_rerank_exp_450'
uv run python -m scripts.build_hierarchical_knowledge_base --backend milvus --bm25 --parent-chunk-size 2000 --leaf-chunk-size 450 --leaf-chunk-overlap 64

# 扁平索引（补充实验）
$env:MILVUS_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_450'
$env:MILVUS_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_450_sparse'
uv run python -m scripts.build_knowledge_base --backend milvus --chunk-size 450 --chunk-overlap 64
uv run python -m scripts.build_knowledge_base --backend milvus --bm25 --chunk-size 450 --chunk-overlap 64
```

### 5.2 运行评估

```powershell
# 分层路径
$env:MILVUS_HIERARCHICAL_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_450'
$env:MILVUS_HIERARCHICAL_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_450_sparse'
$env:POSTGRES_DSN = 'postgresql://kb_pa:kb_pa_dev_password@localhost:5432/kb_pa_rerank_exp_450'
uv run python -m scripts.evaluate_reranker `
  --dataset eval/datasets/rag_qa.jsonl `
  --retrieval-path hierarchical `
  --top-k 1 3 5 `
  --repeats 3 `
  --output eval/reports/reranker_medical_hierarchical.json `
  --markdown-output eval/reports/reranker_medical_hierarchical.md

# 扁平路径
$env:MILVUS_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_450'
$env:MILVUS_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_450_sparse'
uv run python -m scripts.evaluate_reranker `
  --dataset eval/datasets/rag_qa.jsonl `
  --retrieval-path flat `
  --top-k 1 3 5 `
  --repeats 3 `
  --output eval/reports/reranker_medical_flat.json `
  --markdown-output eval/reports/reranker_medical_flat.md
```

---

## 6. 产物清单

| 文件 | 内容 |
|---|---|
| [reranker_medical_hierarchical.json](reranker_medical_hierarchical.json) | 分层路径原始结果，含逐 Query 结果与延迟 |
| [reranker_medical_hierarchical.md](reranker_medical_hierarchical.md) | 分层路径机器生成汇总表 |
| [reranker_medical_flat.json](reranker_medical_flat.json) | 扁平路径原始结果 |
| [reranker_medical_flat.md](reranker_medical_flat.md) | 扁平路径机器生成汇总表 |
| [hierarchical_rerank_medical_manifest.json](hierarchical_rerank_medical_manifest.json) | 分层索引构建清单（Chunk 数、模型、切分参数） |
| [Dense与HierarchicalHybrid对照实验报告.md](Dense与HierarchicalHybrid对照实验报告.md) | 450 配置下 Dense / Hybrid / Hierarchical 对照；含 Auto-merging 统计 |
| `data/raw/knowledge/*.md` | 扩充后的 12 篇医疗健康教育文档 |
| `../datasets/rag_qa.jsonl` | 修正了 12 条 Markdown 标题路径的医疗评估集 |

---

## 7. 局限

- 评估集只有 52 条 Query，正样本 36 条，统计波动较大；结论只适用于当前语料、当前评测集和当前配置。
- 负样本没有纳入 Recall / MRR / nDCG；拒答与误召回需要单独评估。
- 本次未做多随机种子、显著性检验或不同 Reranker 模型的横向对比。
- **当前采用 450 / 64 Tokens 是为了不超出 `BAAI/bge-small-zh-v1.5` 的 512 Tokens 上限；曾尝试 800 Tokens，Dense 会截断，因此该配置的指标已废弃。**
- 当前 450 配置下 Auto-merging 触发率过高，直接影响章节级 Recall；后续需要单独排查阈值、父块评分或评估口径。
- 延迟受 GPU、batch size、模型缓存、候选 Chunk 长度和 Milvus 状态影响；本报告记录的是本机环境下的测量值。
- 本实验仍未复现 65.3% → 92.1%；如果该数字来自其他数据集或配置，需要补充对应材料后再复核。
