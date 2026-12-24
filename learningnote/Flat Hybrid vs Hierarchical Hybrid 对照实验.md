# Flat Hybrid vs Hierarchical Hybrid：同数据集对照实验

## 1. 实验目的

本实验比较两条检索链路：

- **Flat Hybrid**：Dense L3 + BM25 Sparse L3 并发检索，RRF 融合后直接返回 Leaf Chunk。
- **Hierarchical Hybrid**：使用独立的分层 Dense / Sparse Collection 执行同样的 Dense + BM25 + RRF，再通过 PostgreSQL ParentStore 获取 L2 Parent；满足覆盖率条件时执行 L3 → L2 Auto-merging。

本实验不再验证 Auto-merging 是否能够触发。已经通过真实请求确认发生合并；本实验关注它对检索质量、延迟和上下文成本的实际影响。

## 2. 固定数据集

默认使用：

`eval/datasets/rag_qa_expanded.jsonl`

该数据集包含 143 条 Query，分为 95 条正样本和 48 条负样本。脚本运行时会重新读取文件并记录 SHA256，因此报告可以确认两种方案使用的是同一份 Query 和同一份人工标注。

评估相关性仍使用现有的 source / page / section 标注，不为 Hierarchical Hybrid 单独修改标注口径。

## 3. 对照变量

| 项目 | Flat Hybrid | Hierarchical Hybrid |
|---|---|---|
| Dense 模型 | BAAI/bge-small-zh-v1.5 | 相同 |
| Dense / Sparse 算法 | Milvus Dense + 原生 BM25 | 相同 |
| RRF | 相同 rrf_k | 相同 rrf_k |
| Hybrid candidate multiplier | 相同配置 | 相同配置 |
| Query Dataset | rag_qa_expanded.jsonl | 同一文件 |
| Top-K | 1 / 3 / 5 | 1 / 3 / 5 |
| min_score | None | None |
| 最终上下文 Token Budget | 10000 | 10000 |
| 重复轮数 | 默认 3 | 默认 3 |
| 输出层级 | L3 Leaf | L3 Leaf 或合并后的 L2 Parent |
| 预最终候选预算 | 最终 Top-K × 4 的 RRF 候选池，再截取最终 Top-K | 最终 Top-K × 4 的 L3 Leaf 候选池，合并后截取最终 Top-K |

为了避免 Hierarchical 因为先取回更多 Leaf 而获得不公平的召回优势，Flat Hybrid 的 RRF 输出池也扩大到最终 Top-K 的 4 倍，再截取相同的最终 Top-K。这样两组在最终截断前拥有相同的候选预算；区别在于 Hierarchical 会利用额外 Leaf 候选寻找兄弟块并执行 Parent Merge，而 Flat 直接按 RRF 排名取前 K 条。

分层方案额外使用：
- `leaf_candidate_multiplier=4`
- `merge_threshold=0.5`
- `min_children_to_merge=2`
- PostgreSQL ParentStore 中 L2 Parent 的 `metadata.leaf_count`

两种方案使用各自已构建的 Collection。脚本不会自动重建索引，避免实验运行时意外改变被测数据。

## 4. 指标定义

### 4.1 检索质量

- Precision@K：Top-K 中命中的去重评估单元数 / K。
- Precision@Returned：命中的去重评估单元数 / 实际返回的去重评估单元数。
- Recall@K：Top-K 覆盖的相关标注单元数 / 全部相关标注单元数。
- MRR：首次命中相关评估单元的倒数排名。
- 负样本 False Positive Rate：负样本中检索结果非空的 Query 占比。

以上指标复用 `eval/retrieval/metrics.py`，不另写一套评价逻辑。

### 4.2 延迟

- P50 / P95：所有 Query × measured repeats 的检索调用耗时分位数。
- Flat 延迟包含 Embedding、Dense / Sparse 查询和 RRF。
- Hierarchical 延迟还包含 ParentStore 读取和 Auto-merging。
- 不包含 LLM 生成、上下文 Token 计数和首次 Warm-up。

因此，分层方案比 Flat 多出的 ParentStore / Merge 时间会被计入，这是在线请求真实需要承担的成本。

### 4.3 上下文成本

使用项目现有的 `limit_context_by_tokens`、`format_retrieved_context` 和 `count_tokens` 计算最终上下文 Token 数。

两种方案使用相同的 10000 Token 预算和相同的最终 Top-K。报告记录平均值、中位数、P95 和最大值。

注意：Leaf Compression Rate 不等于 Token 节省率。合并 Parent 后文本可能更长，因此必须单独测量最终 Context Tokens。

### 4.4 Auto-merging 行为

- Query Merge Rate：至少合并一个 Parent 的 Query 数 / 全部 Query 数。
- Merged Parent Count：所有 Query 合并的 Parent 总数。
- Merged Leaf Count：被 Parent 替代的 Leaf 数。
- Leaf Compression Rate：被 Parent 替代的 Leaf 数 / 分层检索实际召回的 Leaf 候选数。

这组数据用于确认分层机制在评估集上是否普遍触发，以及压缩了多少 Leaf 候选。

## 5. 运行方式

确保 Milvus 和 PostgreSQL 已启动，且 Flat / Hierarchical 两套 Collection 与 ParentStore 已构建完成。

PowerShell：

```powershell
uv run python -m scripts.compare_flat_hierarchical_hybrid
```

建议正式测量时增加重复轮数：

```powershell
uv run python -m scripts.compare_flat_hierarchical_hybrid --repeats 5
```

也可以显式指定数据集、Top-K 和 Token Budget：

```powershell
uv run python -m scripts.compare_flat_hierarchical_hybrid `
  --dataset eval/datasets/rag_qa_expanded.jsonl `
  --top-k 1 3 5 `
  --repeats 5 `
  --context-budget 10000
```

输出文件：

- `eval/reports/flat_hierarchical_comparison.json`
- `eval/reports/flat_hierarchical_comparison.md`

JSON 保存完整逐 Query 结果，Markdown 保存汇总表格和逐 Query 摘要。

## 6. 实验结果

**待运行：** 当前提交只增加实验脚本和实验说明，没有伪造或预填实验结果。必须在本地连接真实 Milvus + PostgreSQL、使用当前已构建的两套 Collection 执行脚本后，才能填写下列表格。

| 指标 | Flat Hybrid | Hierarchical Hybrid | 差值 |
|---|---:|---:|---:|
| Recall@1 | 待运行 | 待运行 | 待运行 |
| Recall@3 | 待运行 | 待运行 | 待运行 |
| Recall@5 | 待运行 | 待运行 | 待运行 |
| MRR@5 | 待运行 | 待运行 | 待运行 |
| P50 Latency | 待运行 | 待运行 | 待运行 |
| P95 Latency | 待运行 | 待运行 | 待运行 |
| 平均 Context Tokens | 待运行 | 待运行 | 待运行 |
| Context Tokens P95 | 待运行 | 待运行 | 待运行 |
| Negative FPR | 待运行 | 待运行 | 待运行 |

Auto-merging 指标：

| 指标 | Hierarchical Hybrid |
|---|---:|
| Query Merge Rate | 待运行 |
| Merged Parent Count | 待运行 |
| Merged Leaf Count | 待运行 |
| Leaf Compression Rate | 待运行 |

## 7. 结果分析时的判断标准

不能只看 Recall 是否提升，需要结合延迟与上下文成本判断。

1. **Recall / MRR 提升，Token 下降，延迟可接受**：分层方案有较明确的综合收益。
2. **Recall 持平，Token 明显下降**：分层方案主要收益是上下文压缩，可能减少后续 LLM 输入成本。
3. **Recall 提升，但 Token 和延迟都增加**：需要判断更完整的 Parent 上下文是否值得额外成本。
4. **Recall 下降**：重点检查 Parent 的 section / page 标注映射、Parent 内容覆盖范围、Leaf 候选池大小和 Auto-merging 阈值。
5. **Merge Rate 很低**：检查数据集 Query 是否命中同一 Parent 的多个 Leaf，以及 `leaf_count`、候选池大小和 0.5 覆盖率阈值。
6. **负样本 FPR 较高**：说明检索结果非空不代表有充分证据；后续需要结合 Reranker、Evidence Grading 和拒答策略评估。

## 8. 实验边界

- 这是 Retrieval Evaluation，不是最终答案质量评估；不包含 LLM 生成答案的正确性、Faithfulness 或 Citation Accuracy。
- 数据集 SHA256 和 Corpus SHA256 只证明本次运行使用了什么文件，不自动证明 Milvus Collection 与 Corpus 完全一致；正式实验前应确认两套 Collection 都由同一版本知识库构建。
- 两种架构的最终返回单位不同（Leaf 与 Parent），source / page / section 标注可能无法完整表达 Parent 覆盖的所有子章节。若发现分层方案明明返回了正确 Parent 却被判为未命中，应先检查评估单元映射，不应直接修改指标来抬高分数。
- 结果只对本次 Dataset、Corpus、Embedding、Chunker、Collection 和配置成立，不能直接推广为所有 RAG 数据集上的结论。

## 9. 代码入口

- `scripts/compare_flat_hierarchical_hybrid.py`：实验入口。
- `app/rag/factory.py`：创建 Flat / Hierarchical Retriever。
- `app/rag/hybrid_retriever.py`：Dense + Sparse + RRF。
- `app/rag/hierarchical_retriever.py`：ParentStore 读取与 L3 → L2 Auto-merging。
- `app/rag/parent_store.py`：父块存储契约。
- `eval/retrieval/metrics.py`：统一检索质量指标。
- `eval/datasets/rag_qa_expanded.jsonl`：固定评估集。
