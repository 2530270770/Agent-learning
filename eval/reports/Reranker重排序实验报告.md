# Reranker 重排序离线实验报告

> 实验目标：在扩充后的医疗健康知识库上复核“候选池扩展 + Cross-Encoder 二阶段精排”的效果，并继续核对简历中的 **“Recall@5 从 65.3% 提升至 92.1%”** 是否能在当前仓库复现。
>
> 实验日期：2026-12-27  
> 代码基线：`refactor/rag-module-consolidation` @ `0298ac1`（本次文档扩充前 HEAD）
> 本次改动：扩充 12 篇医疗健康文档，并将 L3 / 扁平分块上限由 450 / 64 Tokens 调整为 800 / 100 Tokens
> 数据：扩充后的 `data/raw/knowledge/` 医疗健康语料 + 修正后的 `eval/datasets/rag_qa.jsonl`

## 结论先行

1. **目标数字仍未复现。** 在扩充后的语料和 800-Token 检索块上，分层 Hybrid 的 RRF 基线 Recall@5 为 **94.44%**，加入 Cross-Encoder 后为 **97.22%**；扁平路径为 **91.67% → 97.22%**。当前结果中仍不存在“Recall@5 从 65.3% 提升到 92.1%”这一组数字。
2. **扩容后 Reranker 的收益更明显，并且不再只体现在 Top-1。** 分层路径上：
   - Recall@1：30.56% → 55.56%（+25.00pp）
   - Recall@3：80.56% → 91.67%（+11.11pp）
   - Recall@5：94.44% → 97.22%（+2.78pp）
   - MRR@5：0.5412 → 0.7208（+0.1796）
   - nDCG@5：0.6420 → 0.7843（+0.1422）
3. **扁平分块路径也有一致收益。** Recall@1 从 50.00% 提升到 55.56%，Recall@3 从 86.11% 提升到 94.44%，Recall@5 从 91.67% 提升到 97.22%；MRR@5 从 0.6731 提升到 0.7338。
4. **文档变长、分块变大会增加重排成本。** 分层路径 P50 从 73.81ms 增加到 1291.53ms，扁平路径从 15.49ms 增加到 949.66ms；延迟包含 Dense、BM25、RRF 与 Cross-Encoder 打分，分层路径还包含 Auto-merging 与 ParentStore 访问，不包含 LLM 生成。
5. 本次同时改变了语料内容和分块参数，因此**不能把指标变化单独归因于语料扩充或分块调整中的某一个因素**。如果要在简历中使用 65.3% → 92.1%，仍需要补充该数字对应的评测集、索引配置和原始报告。

本报告记录了扩充后的真实实验结果、复现命令和可替代的简历表述建议。未通过修改数据或指标口径去凑目标数字。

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

为了让每章每节在检索时拥有更完整的上下文，本次同时把默认分块上限从 L3 / 扁平 450 / 64 Tokens 调整为 800 / 100 Tokens，L2 上限仍为 2000 Tokens。扩充前后的检索块统计如下（包含目录 README，共 13 篇）：

| 统计项 | 扩充前（450 Tokens） | 扩充后（800 Tokens） |
|---|---:|---:|
| L1 文档根节点 | 13 | 13 |
| L2 父块 | 186 | 193 |
| L3 叶子块 | 186 | 199 |
| L3 平均 / 中位 Token | 152.0 / 142.0 | 456.8 / 491.0 |
| 扁平 Chunk 数 | 206 | 262 |
| 扁平平均 / 中位 Token | 141.9 / 134.0 | 358.9 / 404.0 |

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
| Dense Collection | `knowledge_chunks_rerank_medical_v3` | `knowledge_chunks_rerank_medical_flat_v3` |
| Sparse Collection | `knowledge_chunks_rerank_medical_v3_sparse` | `knowledge_chunks_rerank_medical_flat_v3_sparse` |
| ParentStore | PostgreSQL `kb_pa_rerank_exp_v3` | 不涉及 |
| 分层 Chunk 数 | L1=13，L2=193，L3=199 | — |
| 扁平 Chunk 数 | — | 262 |
| 分块参数 | L2=2000 Tokens，L3=800 Tokens，重叠 100 Tokens | 800 Tokens，重叠 100 Tokens |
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
| RRF | 1 | 0.3056 | 0.3056 | 0.3056 | 0.3056 | 73.81 | 87.44 |
| RRF | 3 | 0.2685 | 0.8056 | 0.5093 | 0.5847 | 73.81 | 87.44 |
| RRF | 5 | 0.1889 | 0.9444 | 0.5412 | 0.6420 | 73.81 | 87.44 |
| RRF + Reranker | 1 | **0.5556** | **0.5556** | **0.5556** | **0.5556** | 1291.53 | 1485.96 |
| RRF + Reranker | 3 | **0.3056** | **0.9167** | **0.7083** | **0.7616** | 1291.53 | 1485.96 |
| RRF + Reranker | 5 | **0.1944** | **0.9722** | **0.7208** | **0.7843** | 1291.53 | 1485.96 |

相对 RRF 的变化：

| 指标 | K=1 | K=3 | K=5 |
|---|---:|---:|---:|
| Recall | +0.2500 | +0.1111 | +0.0278 |
| Precision | +0.2500 | +0.0370 | +0.0056 |
| MRR | +0.2500 | +0.1991 | +0.1796 |
| nDCG | +0.2500 | +0.1769 | +0.1422 |

### 2.2 补充实验：Flat Hybrid

原始结果文件：[reranker_medical_flat.json](reranker_medical_flat.json)  
机器生成表格：[reranker_medical_flat.md](reranker_medical_flat.md)

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| RRF | 1 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 15.49 | 19.08 |
| RRF | 3 | 0.2870 | 0.8611 | 0.6620 | 0.7133 | 15.49 | 19.08 |
| RRF | 5 | 0.1833 | 0.9167 | 0.6731 | 0.7348 | 15.49 | 19.08 |
| RRF + Reranker | 1 | **0.5556** | **0.5556** | **0.5556** | **0.5556** | 949.66 | 1110.00 |
| RRF + Reranker | 3 | **0.3148** | **0.9444** | **0.7269** | **0.7827** | 949.66 | 1110.00 |
| RRF + Reranker | 5 | **0.1944** | **0.9722** | **0.7338** | **0.7947** | 949.66 | 1110.00 |

Flat 路径与分层路径方向一致：Reranker 提升了 Top-1、Recall@3、Recall@5、MRR 与 nDCG，没有出现上一版实验中的 Recall@3 下降。

### 2.3 延迟汇总

| 路径 | 模式 | P50 ms | P95 ms | 平均 ms |
|---|---|---:|---:|---:|
| Hierarchical | RRF | 73.81 | 87.44 | 74.08 |
| Hierarchical | RRF + Reranker | 1291.53 | 1485.96 | 1301.17 |
| Flat | RRF | 15.49 | 19.08 | 15.77 |
| Flat | RRF + Reranker | 949.66 | 1110.00 | 946.83 |

延迟样本为 52 条 Query × 3 轮 = 156 次；P50/P95 的原始样本见 JSON 报告。GPU 型号、batch size、模型版本以及候选 Chunk 长度都会影响绝对延迟，报告中的数值只作为本机、本配置下的相对比较。

---

## 3. 结果分析

### 3.1 为什么仍未出现 65.3% → 92.1%

在当前扩充语料、800-Token 分块和现有评估口径下：

- 分层路径 RRF 基线 Recall@5 为 94.44%，Reranker 后为 97.22%；
- 扁平路径 RRF 基线 Recall@5 为 91.67%，Reranker 后为 97.22%；
- Reranker 只在已有候选池内重新排序，Recall@5 的上限仍由候选池的召回决定。当前候选池已经覆盖了绝大多数可回答 Query，因此 Recall@5 的提升空间有限。

因此，**“Recall@5 从 65.3% 提升到 92.1%”在当前数据、当前代码、当前分块配置下仍无法复现**。这组数字可能来自另一份更大的评测集、不同的索引/分块配置，或不同的指标口径；需要原始数据与配置才能进一步核对。本次没有为了目标数字重新挑选指标或修改标签。

### 3.2 Reranker 实际带来的收益

扩充语料后，Reranker 的收益更全面：

- 分层路径 Recall@1 从 30.56% 提升到 55.56%，绝对提升 25.00 个百分点；
- Recall@3 从 80.56% 提升到 91.67%，说明相关结果更多进入前三；
- Recall@5 从 94.44% 提升到 97.22%；
- MRR@5 从 0.5412 提升到 0.7208，nDCG@5 从 0.6420 提升到 0.7843，说明排序质量整体改善；
- 扁平分块路径同样提升了 Top-1、Recall@3、Recall@5、MRR 与 nDCG。

这些收益来自 Cross-Encoder 对 Query 与候选 Chunk 的联合打分，而不是额外的召回；前提是目标 Chunk 已经进入 RRF 候选池。

### 3.3 语料扩充与分块参数的影响

扩容后每篇文档约 7,482 字符，每节内容更完整，800-Token 的检索块能保留更多上下文。与此同时，增大 Chunk 会让候选文本变长，Cross-Encoder 需要处理更多 Token，因此重排延迟明显上升（分层路径 P50 增加约 1.22 秒）。

需要特别说明：分层检索的 Auto-merging 与分块粒度存在交互。在较小 L3 下，一个 Query 更容易命中同一章节的多个叶子块并触发向上合并；当候选被替换为 L1 文档根节点时，章节级标签不会直接命中，章节级 Recall 会因此对分块参数敏感。本次最终采用 800-Token 配置，但只报告该配置下的结果，未进行完整的分块参数稳健性扫描。

### 3.4 延迟与候选池扩展

- 候选池从最终 5 条扩展到 15 条进行精排，Cross-Encoder 的成本明显高于 RRF 检索。
- 分层路径 P50 从 73.81ms 增加到 1291.53ms，增加约 1217.72ms；扁平路径 P50 从 15.49ms 增加到 949.66ms，增加约 934.17ms。
- 延迟增加既来自 15 条候选的 Cross-Encoder 打分，也来自候选 Chunk 长度从 450 增加到 800。
- 如果生产环境更看重延迟，可以通过 `RERANKER_ENABLED=false` 关闭精排，或降低 `RERANKER_CANDIDATE_MULTIPLIER`；当前项目的默认候选倍数为 3。

---

## 4. 可写入简历的表述建议

基于本次可以复现的实验，建议将 Reranker 相关表述改为可核对的指标，例如：

> 集成 `BAAI/bge-reranker-v2-m3` Cross-Encoder，在扩充后的 12 篇医疗健康教育文档、52 条 Query 评测集上进行 RRF 与 RRF + Reranker 的离线对照：分层路径 Recall@1 从 **30.56%** 提升至 **55.56%**，Recall@3 从 **80.56%** 提升至 **91.67%**，Recall@5 从 **94.44%** 提升至 **97.22%**，MRR@5 从 **0.5412** 提升至 **0.7208**，nDCG@5 从 **0.6420** 提升至 **0.7843**；同时记录约 1.29s 的 P50 精排延迟开销。

如果希望突出 Reranker 对 Top-1 的影响，可以使用：

> 集成 `BAAI/bge-reranker-v2-m3` Cross-Encoder，在 52 条医疗健康检索评测集（36 条可回答）上进行二阶段精排：分层路径 Recall@1 从 **30.56%** 提升至 **55.56%**，扁平分块路径 Recall@5 从 **91.67%** 提升至 **97.22%**。

如果坚持使用原来的数字，需要补充其来源，例如：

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
# 分层索引（主实验；当前默认参数为 2000/800/100）
$env:MILVUS_HIERARCHICAL_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_v3'
$env:MILVUS_HIERARCHICAL_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_v3_sparse'
$env:POSTGRES_DSN = 'postgresql://kb_pa:kb_pa_dev_password@localhost:5432/kb_pa_rerank_exp_v3'
uv run python -m scripts.build_hierarchical_knowledge_base --backend milvus --bm25 --parent-chunk-size 2000 --leaf-chunk-size 800 --leaf-chunk-overlap 100

# 扁平索引（补充实验）
$env:MILVUS_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_v3'
$env:MILVUS_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_v3_sparse'
uv run python -m scripts.build_knowledge_base --backend milvus --chunk-size 800 --chunk-overlap 100
uv run python -m scripts.build_knowledge_base --backend milvus --bm25 --chunk-size 800 --chunk-overlap 100
```

### 5.2 运行评估

```powershell
# 分层路径
$env:MILVUS_HIERARCHICAL_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_v3'
$env:MILVUS_HIERARCHICAL_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_v3_sparse'
$env:POSTGRES_DSN = 'postgresql://kb_pa:kb_pa_dev_password@localhost:5432/kb_pa_rerank_exp_v3'
uv run python -m scripts.evaluate_reranker `
  --dataset eval/datasets/rag_qa.jsonl `
  --retrieval-path hierarchical `
  --top-k 1 3 5 `
  --repeats 3 `
  --output eval/reports/reranker_medical_hierarchical.json `
  --markdown-output eval/reports/reranker_medical_hierarchical.md

# 扁平路径
$env:MILVUS_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_v3'
$env:MILVUS_SPARSE_COLLECTION_NAME = 'knowledge_chunks_rerank_medical_flat_v3_sparse'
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
| `data/raw/knowledge/*.md` | 扩充后的 12 篇医疗健康教育文档 |
| `../datasets/rag_qa.jsonl` | 修正了 12 条 Markdown 标题路径的医疗评估集 |

---

## 7. 局限

- 评估集只有 52 条 Query，正样本 36 条，统计波动较大；结论只适用于当前语料、当前评测集和当前配置。
- 负样本没有纳入 Recall / MRR / nDCG；拒答与误召回需要单独评估。
- 本次未做多随机种子、显著性检验或不同 Reranker 模型的横向对比。
- 本次同时扩大语料和分块，指标变化不能单独归因于语料内容或分块参数；需要进一步做单因素对照。
- 当前 Dense 模型 `BAAI/bge-small-zh-v1.5` 的最大输入长度为 512 Tokens。800-Token 的 L3 / 扁平 Chunk 在 Dense 编码时会被截断，BM25 与 Reranker 仍使用完整文本；如果要在 Dense 分支完整编码 800 Tokens，需要更换支持更长上下文的 Embedding 模型。
- 延迟受 GPU、batch size、模型缓存、候选 Chunk 长度和 Milvus 状态影响；本报告记录的是本机环境下的测量值。
- 本实验仍未复现 65.3% → 92.1%；如果该数字来自其他数据集或配置，需要补充对应材料后再复核。
