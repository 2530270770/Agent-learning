# Hybrid Retrieval 参数调优

## 核心概念

Hybrid Retrieval 的关键参数包括 Dense Top-K、Sparse Top-K、候选扩展比例、RRF 平滑常数和最终 Top-K。调参应使用固定评估集，对 Dense-only、Sparse-only 和 Hybrid 做对照实验。

## 实现要点与工程实践

RRF 依据排名融合，k 参数影响高排名与低排名的分数差异。不要仅凭单个 Query 的输出调整参数；需要同时观察 Recall、MRR 和延迟。

## 与 RAG Knowledge Agent 的联系

该主题可以作为知识库 Agent 的独立知识点。设计时应明确职责边界、配置项、失败语义和观测指标，并通过小规模实验验证，而不是仅凭理论判断是否引入。

## 建议验证

- 覆盖正常路径、边界条件和异常路径。
- 记录输入数据版本、配置、结果质量与延迟。
- 将实验结果与当前基线对比，保留可复现的配置。

## 参考资料

- 官方文档：https://milvus.io/docs/multi-vector-search.md
