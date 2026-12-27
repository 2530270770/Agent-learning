# Reranker 重排序离线实验报告

> 实验目标：复核“候选池扩展 + Cross-Encoder 二阶段精排”在医疗健康知识库检索上的效果，并重点核对简历中的 **“Recall@5 从 65.3% 提升至 92.1%”** 是否能在当前仓库复现。
>
> 实验日期：2026-12-27  
> 代码基线：`refactor/rag-module-consolidation` @ `4c8737e`（实验前 HEAD）  
> 数据：当前 `data/raw/knowledge/` 医疗健康语料 + 修正后的 `eval/datasets/rag_qa.jsonl`

## 结论先行

1. **目标数字未能复现。** 在当前 52 条医疗健康评测集（36 条可回答）上，分层 Hybrid 的 RRF 基线 Recall@5 已经是 **100.00%**，加入 Cross-Encoder 后仍为 **100.00%**；不存在从 65.3% 提升到 92.1% 的空间。
2. **Reranker 确实改善了排序质量，但主要体现在 Top-1 / MRR / nDCG，而不是 Recall@5。** 分层路径上：
   - Recall@1：63.89% → 80.56%（+16.67pp）
   - MRR@5：0.7986 → 0.8843（+0.0856）
   - nDCG@5：0.8503 → 0.9135（+0.0632）
3. **Reranker 不是所有 K 都单调提升。** 当前数据上 Recall@3 反而下降（分层 97.22% → 94.44%，扁平 100.00% → 91.67%），这是“重排把相关结果挤出 Top-3、但仍在 Top-5”的结果。
4. **延迟成本明确。** 分层路径 P50 从 59.39ms 增加到 519.19ms，P95 从 69.96ms 增加到 569.20ms。
5. 如果要在简历中使用“Recall@5 65.3% → 92.1%”，需要补充该数字对应的原始评测集、索引配置和报告；**仅凭当前仓库资料，不建议继续使用这个表述**。

因此，本报告同时记录了真实实验结果、复现命令和可替代的简历表述建议。未通过修改数据或指标口径去凑目标数字。

---

## 1. 实验设置

### 1.1 知识库与数据

| 项目 | 配置 |
|---|---|
| 语料 | `data/raw/knowledge/`，12 篇中文健康教育文档 + 目录说明 README，共 13 个 Markdown 文件 |
| 评估集 | `eval/datasets/rag_qa.jsonl`，52 条 Query |
| 正样本 | 36 条，覆盖 12 篇文档 |
| 负样本 | 16 条（8 条医疗近领域 + 8 条领域外） |
| 评估集 SHA256 | `da53d9b2c80c8c6b5294c3283f31bc73614c7867da6667e0fed50d8579547c59` |
| 质量指标口径 | 仅在 36 条可回答 Query 上做宏平均 |
| 负样本口径 | 本脚本只做延迟采集；Recall / MRR / nDCG 不包含负样本 |
| 标签层级 | 来源路径 + Markdown 标题路径（`H1 > H2 > H3`） |

#### 数据修复说明

实验前发现 `rag_qa.jsonl` 中有 12 条正样本的 `section` 标签缺少中间 Markdown 层级。例如：

```text
标签：刷牙时牙龈出血：常见原因、处理方法与就医信号 > 1. 牙菌斑相关牙龈炎
实际：刷牙时牙龈出血：常见原因、处理方法与就医信号 > 常见原因 > 1. 牙菌斑相关牙龈炎
```

`load_dataset()` 会校验标题路径必须存在于来源文件中，因此这些标签会导致评估无法运行。本次已将 12 条标签补齐为完整的标题层级路径，然后重新运行实验。修正后 `load_dataset()` 校验通过。

### 1.2 索引配置

本次实验使用独立的 Milvus Collection 和独立的 PostgreSQL 数据库，避免覆盖主库中已有的分层索引。

| 项目 | 分层主实验 | 扁平补充实验 |
|---|---|---|
| Dense Collection | `knowledge_chunks_rerank_medical` | `knowledge_chunks_rerank_medical_flat` |
| Sparse Collection | `knowledge_chunks_rerank_medical_sparse` | `knowledge_chunks_rerank_medical_flat_sparse` |
| ParentStore | PostgreSQL `kb_pa_rerank_exp` | 不涉及 |
| 分层 Chunk 数 | L1=13，L2=123，L3=123 | — |
| 扁平 Chunk 数 | — | 143 |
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
- 延迟统计：包含 Dense、BM25、RRF、Auto-merging、ParentStore 与 Cross-Encoder 打分；**不包含 LLM 生成**。所有 Query 预热后测量，首次预热请求不计入延迟。

---

## 2. 实验结果

### 2.1 主实验：Hierarchical Hybrid（Agent 默认路径）

原始结果文件：[reranker_medical_hierarchical.json](reranker_medical_hierarchical.json)  
机器生成表格：[reranker_medical_hierarchical.md](reranker_medical_hierarchical.md)

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| RRF | 1 | 0.6389 | 0.6389 | 0.6389 | 0.6389 | 59.39 | 69.96 |
| RRF | 3 | 0.3241 | 0.9722 | 0.7917 | 0.8383 | 59.39 | 69.96 |
| RRF | 5 | 0.2000 | **1.0000** | 0.7986 | 0.8503 | 59.39 | 69.96 |
| RRF + Reranker | 1 | **0.8056** | **0.8056** | **0.8056** | **0.8056** | 519.19 | 569.20 |
| RRF + Reranker | 3 | 0.3148 | 0.9444 | **0.8704** | **0.8895** | 519.19 | 569.20 |
| RRF + Reranker | 5 | 0.2000 | **1.0000** | **0.8843** | **0.9135** | 519.19 | 569.20 |

相对 RRF 的变化：

| 指标 | K=1 | K=3 | K=5 |
|---|---:|---:|---:|
| Recall | +0.1667 | -0.0278 | 0.0000 |
| Precision | +0.1667 | -0.0093 | 0.0000 |
| MRR | +0.1667 | +0.0787 | +0.0856 |
| nDCG | +0.1667 | +0.0513 | +0.0632 |

### 2.2 补充实验：Flat Hybrid

原始结果文件：[reranker_medical_flat.json](reranker_medical_flat.json)  
机器生成表格：[reranker_medical_flat.md](reranker_medical_flat.md)

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| RRF | 1 | 0.6389 | 0.6389 | 0.6389 | 0.6389 | 13.52 | 18.84 |
| RRF | 3 | 0.3333 | 1.0000 | 0.8148 | 0.8631 | 13.52 | 18.84 |
| RRF | 5 | 0.2000 | **1.0000** | 0.8148 | 0.8631 | 13.52 | 18.84 |
| RRF + Reranker | 1 | **0.8056** | **0.8056** | **0.8056** | **0.8056** | 444.80 | 508.11 |
| RRF + Reranker | 3 | 0.3056 | 0.9167 | **0.8565** | **0.8720** | 444.80 | 508.11 |
| RRF + Reranker | 5 | 0.2000 | **1.0000** | **0.8773** | **0.9079** | 444.80 | 508.11 |

Flat 路径的排序指标也提升了 Top-1 / MRR / nDCG，但 Recall@3 从 100% 降到 91.67%，Recall@5 保持 100%。这与分层路径的结论一致：**在当前数据集上，Reranker 的收益是“排序更靠前”，而不是 Recall@5 的进一步提升。**

### 2.3 延迟汇总

| 路径 | 模式 | P50 ms | P95 ms | 平均 ms |
|---|---|---:|---:|---:|
| Hierarchical | RRF | 59.39 | 69.96 | 60.35 |
| Hierarchical | RRF + Reranker | 519.19 | 569.20 | 517.68 |
| Flat | RRF | 13.52 | 18.84 | 14.08 |
| Flat | RRF + Reranker | 444.80 | 508.11 | 451.04 |

延迟样本为 52 条 Query × 3 轮 = 156 次；P50/P95 的原始样本见 JSON 报告。GPU 型号、batch size、模型版本都会影响绝对延迟，报告中的数值只作为本机、本配置下的相对比较。

---

## 3. 结果分析

### 3.1 为什么 Recall@5 没有提升

Recall@5 衡量“前 5 条中是否覆盖了标注的相关章节”。当前医疗评估集只有 52 条 Query，语料只有 12 篇文档，检索任务相对集中：

- 分层 RRF 基线在 36 条可回答 Query 上已经全部命中 Top-5（Recall@5 = 100%）。
- 扁平 RRF 基线同样达到 100%。
- Reranker 只能在已有候选池内重新排序，无法把候选池外的文档召回到 Top-5；当基线已经达到上限时，Recall@5 自然没有提升空间。

因此，**“Recall@5 从 65.3% 提升到 92.1%”在当前数据、当前代码和当前评估口径下无法复现**。出现这个数字可能来自另一份更大的评测集、不同的索引/分块配置，或不同的指标口径；需要原始数据与配置才能进一步核对。

### 3.2 Reranker 实际带来的收益

Reranker 的主要收益体现在排序质量：

- Top-1 命中率（Recall@1 / Precision@1）从 63.89% 提升到 80.56%，绝对提升 16.67 个百分点。
- MRR@5 从 0.7986 提升到 0.8843，说明相关结果平均更靠前。
- nDCG@5 从 0.8503 提升到 0.9135，说明靠前位置的相关性更好。
- 这些提升来自 Cross-Encoder 对 Query 与候选 Chunk 的联合打分，而不是额外的召回。

### 3.3 Recall@3 下降的原因

部分 Query 原本有一个相关结果排在前 3，但 Reranker 将一个非相关候选提升到前 3，同时把相关结果推到第 4/5 位，因此：

- Top-1 变好；
- Top-3 召回变差；
- Top-5 召回不变。

这不是代码 Bug，而是重排模型在特定样本上的排序选择；它也说明 Reranker 并非对所有 K 单调有效，需要结合业务对 Top-K 的容忍度评估。

### 3.4 延迟与候选池扩展

- 候选池从最终 5 条扩展到 15 条进行精排，Cross-Encoder 的成本明显高于 RRF 检索。
- 分层路径 P50 从 59.39ms 增加到 519.19ms，约增加 459.80ms；扁平路径 P50 从 13.52ms 增加到 444.80ms，约增加 431.28ms。
- 如果生产环境更看重延迟，可以通过 `RERANKER_ENABLED=false` 关闭精排，或降低 `RERANKER_CANDIDATE_MULTIPLIER`；当前项目的默认候选倍数为 3。

---

## 4. 可写入简历的表述建议

基于本次可以复现的实验，建议将 Reranker 相关表述改为可核对的指标，例如：

> 集成 `BAAI/bge-reranker-v2-m3` Cross-Encoder，在医疗健康检索评测集（52 条 Query，36 条可回答）上进行 RRF 与 RRF + Reranker 的离线对照：Recall@1 从 **63.89%** 提升至 **80.56%**，MRR@5 从 **0.7986** 提升至 **0.8843**，nDCG@5 从 **0.8503** 提升至 **0.9135**；Recall@5 基线已达 100%，实验同时记录了约 460ms 的 P50 精排延迟开销。

或者保留原来的数字，但需补充其来源，例如：

> 在 XXX 条 Query、XXX 篇文档的医疗指南评测集上，加入 Cross-Encoder 后 Recall@5 从 65.3% 提升至 92.1%。

如果补充材料中无法提供该 65.3% / 92.1% 对应的数据集、索引配置和原始报告，建议不要继续使用这个表述。

另外，历史技术语料上的 `eval/reports/reranker_comparison.md` 可以复现的是：

- Recall@3：83.16% → 91.58%
- Recall@5：95.79% → 95.79%
- MRR@5：0.6751 → 0.8328

这与 65.3% → 92.1% 也不一致。

---

## 5. 复现方式

### 5.1 构建隔离索引

本次实验使用独立的 Collection 与数据库，不修改主索引：

```powershell
# 分层索引（主实验）
$env:MILVUS_HIERARCHICAL_COLLECTION_NAME = 'knowledge_chunks_rerank_medical'
$env:MILVUS_HIERARCHICAL_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_sparse'
$env:POSTGRES_DSN = 'postgresql://kb_pa:kb_pa_dev_password@localhost:5432/kb_pa_rerank_exp'
uv run python -m scripts.build_hierarchical_knowledge_base --backend milvus --bm25

# 扁平索引（补充实验）
$env:MILVUS_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat'
$env:MILVUS_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_sparse'
uv run python -m scripts.build_knowledge_base --backend milvus
uv run python -m scripts.build_knowledge_base --backend milvus --bm25
```

### 5.2 运行评估

```powershell
# 分层路径
$env:MILVUS_HIERARCHICAL_COLLECTION_NAME = 'knowledge_chunks_rerank_medical'
$env:MILVUS_HIERARCHICAL_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_sparse'
$env:POSTGRES_DSN = 'postgresql://kb_pa:kb_pa_dev_password@localhost:5432/kb_pa_rerank_exp'
uv run python -m scripts.evaluate_reranker `
  --dataset eval/datasets/rag_qa.jsonl `
  --retrieval-path hierarchical `
  --top-k 1 3 5 `
  --repeats 3 `
  --output eval/reports/reranker_medical_hierarchical.json `
  --markdown-output eval/reports/reranker_medical_hierarchical.md

# 扁平路径
$env:MILVUS_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat'
$env:MILVUS_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_sparse'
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
| `../datasets/rag_qa.jsonl` | 修正了 12 条 Markdown 标题路径的医疗评估集 |

---

## 7. 局限

- 评估集只有 52 条 Query，正样本 36 条，统计波动较大；结论只适用于当前语料、当前评测集和当前配置。
- 负样本没有纳入 Recall / MRR / nDCG；拒答与误召回需要单独评估。
- 本次未做多随机种子、显著性检验或不同 Reranker 模型的横向对比。
- 延迟受 GPU、batch size、模型缓存和 Milvus 状态影响；本报告记录的是本机环境下的测量值。
- 本实验没有复现 65.3% → 92.1%；如果该数字来自其他数据集或配置，需要补充对应材料后再复核。
