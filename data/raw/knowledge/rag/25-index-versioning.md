# RAG Index Versioning 知识库索引版本管理

## 核心概念

Index Versioning 为每次知识库构建记录语料快照、Embedding 模型、切分参数、向量维度、Metric、Sparse Analyzer 和构建时间。它使检索结果可复现，并支持新旧索引对比与回滚。

## 实现要点与工程实践

不要在生产 Collection 上无记录地覆盖索引。可使用版本化 Collection 与 Alias 切换；旧版本应在确认回滚窗口结束后再清理。

## 与 RAG Knowledge Agent 的联系

该主题可以作为知识库 Agent 的独立知识点。设计时应明确职责边界、配置项、失败语义和观测指标，并通过小规模实验验证，而不是仅凭理论判断是否引入。

## 建议验证

- 覆盖正常路径、边界条件和异常路径。
- 记录输入数据版本、配置、结果质量与延迟。
- 将实验结果与当前基线对比，保留可复现的配置。

## 参考资料

- 官方文档：https://milvus.io/docs/manage-aliases.md
