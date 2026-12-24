# Hybrid Retrieval Benchmark 候选统计修复记录

## 背景与问题

在运行：

~~~powershell
uv run python -m scripts.evaluate_hybrid_retrieval --modes dense sparse hybrid --repeats 3
~~~

时，评估脚本原先对 Dense、Sparse、Hybrid 三种模式统一读取 `RetrievalTrace.parameters` 中的：

- `dense_candidate_count`
- `sparse_candidate_count`
- `unique_candidate_count`

但 Dense / Sparse 单路 Retriever 的 Trace 不保证包含 Hybrid 专用字段。缺失字段被默认成 0，随后脚本仍然套用：

~~~text
overlap = dense_count + sparse_count - unique_count
~~~

例如 Dense 实际返回 5 个候选时，统计可能变成 Dense=0、Sparse=0、Unique=5、Overlap=-5。这不是检索算法产生了负数交集，而是评估脚本混淆了单路返回量与 Hybrid 融合候选池统计口径。

## 修复设计

### 1. 按检索模式统计候选数

新增 `candidate_counts_for_result(mode, result)`，统一负责生成每条 Query 的候选统计：

| 模式 | Dense count | Sparse count | Unique count | Overlap |
|---|---:|---:|---:|---|
| Dense | 实际返回候选数 | 0 | 实际返回候选数 | N/A（None） |
| Sparse | 0 | 实际返回候选数 | 实际返回候选数 | N/A（None） |
| Hybrid | Trace 中 Dense 数 | Trace 中 Sparse 数 | RRF 去重并集数 | Dense + Sparse - Unique |

这里的单路候选数取 `len(result.candidates)`，表示该 Retriever 本次实际返回的结果数；它不是底层 Milvus 扫描或内部访问的向量数量。

Hybrid 的候选数仍从 `RetrievalTrace.parameters` 读取，因为 Dense / Sparse 两路候选在 RRF 前的数量以及去重并集只有 Hybrid 融合链路能提供。

### 2. 单路模式不计算 Overlap

单路检索没有第二个候选集合，因此 Overlap 是“不适用”，不是 0。

代码使用 `overlap_count: None` 表示 N/A。候选统计汇总时只聚合有定义的 overlap：

- 有 Hybrid 数据：计算 mean / min / max 和平均 overlap ratio。
- 只有 Dense 或 Sparse：`overlap_count.count=0`，mean / min / max 和 `mean_overlap_ratio` 为 JSON `null`。
- 不再把单路候选数带入两路交集公式，也不会产生负数。

### 3. 增加 Hybrid 统计一致性检查

Hybrid overlap 根据集合关系必须满足：

~~~text
0 <= overlap <= min(dense_count, sparse_count)
~~~

如果 Trace 中候选统计互相矛盾，评估会抛出明确的 `ValueError`，而不是继续生成误导性的报告。

## 修改文件

- `scripts/evaluate_hybrid_retrieval.py`
  - 新增 `candidate_counts_for_result()`。
  - 修改 `summarize_candidate_counts()`，支持 overlap 不适用的情况。
  - `evaluate_mode()` 根据 mode 生成候选统计。
- `tests/test_evaluate_hybrid_retrieval.py`
  - 增加 Dense / Sparse 单路候选数测试。
  - 增加单路 overlap 为 N/A 的汇总测试。
  - 增加 Hybrid overlap 正常计算测试。
  - 增加 Hybrid 不可能候选统计的异常测试。

## 验证方式

在项目本地 PowerShell 环境执行：

~~~powershell
uv run pytest -q tests/test_evaluate_hybrid_retrieval.py
uv run python -m scripts.evaluate_hybrid_retrieval --modes dense sparse hybrid --repeats 3
~~~

建议再运行完整测试：

~~~powershell
uv run pytest -q
~~~

本次代码提交通过 GitHub 文件更新接口写入目标分支；没有在本次远程编辑过程中执行用户本地 Python 环境，因此不能把测试标记为已通过。请以本地 pytest 输出作为最终验证依据。

## 重新生成报告与旧报告说明

修复后重新运行评估命令，覆盖生成：

- `eval/reports/hybrid_retrieval_comparison.json`
- `eval/reports/hybrid_retrieval_comparison.md`

此前生成的报告中，Dense / Sparse 的候选池统计可能存在错误，尤其是负数 overlap；这些字段不应继续用于分析。原有 Recall、Precision、MRR 和延迟数据并非由该 overlap 公式计算，因此本次统计 Bug 本身不意味着这些质量或延迟指标也失效。为保持报告一致性，仍建议重新运行并提交新报告。

## 统计口径边界

- `dense_candidate_count` / `sparse_candidate_count`：各分支实际交给融合层的候选数。
- `unique_candidate_count`：Hybrid 中 Dense 与 Sparse 合并并按 chunk 去重后的候选并集数量，发生最终 Top-K 截断前。
- `overlap_count`：两路候选交集数量，只对 Hybrid 有定义。
- 这些统计描述 Retriever 输出和 RRF 融合前后的候选集合，不代表 Milvus 内部扫描量。
