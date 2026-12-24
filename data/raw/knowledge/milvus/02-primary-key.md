# Milvus Primary Key 与业务 ID

## 核心概念

Primary Key 唯一标识 Collection 中的 Entity，可使用 INT64 或 VARCHAR。业务中的 document_id、chunk_id 与 Milvus 主键不是天然同一个概念：一个文档可以拆成多个 Chunk，每个 Chunk 都需要唯一身份。

## 实现要点与工程实践

主键策略要考虑重建、更新和幂等写入。若使用 AutoID，应用仍需保存业务 ID 与 Milvus ID 的映射。

## 与 RAG Knowledge Agent 的联系

在知识库项目中，这一主题应作为独立能力或设计约束理解。实现时优先明确输入输出契约、数据来源、失败语义和可观测性，再决定是否引入额外组件。检索系统需要保留可追踪的文档标识和运行配置，避免只保存最终文本而丢失诊断信息。

## 建议验证

- 为正常输入、边界输入和失败场景准备测试样例。
- 记录关键参数、结果质量、延迟和资源消耗。
- 与当前基线方案对比，确认复杂度是否换来了可量化收益。

## 参考资料

- 官方文档：https://milvus.io/docs/primary-field.md
