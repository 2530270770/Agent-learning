# Milvus Schema 设计

## 核心概念

Collection Schema 定义实体字段、数据类型、主键、向量维度和可选函数。常见字段包括 Primary Key、原始文本、Dense Vector、Sparse Vector 和 Metadata。Schema 应围绕查询模式设计，而不是简单复制原始文件字段。

## 实现要点与工程实践

向量维度必须与 Embedding 模型一致；VARCHAR 长度、字段类型和 Analyzer 需要按数据特点设置。Schema 变更能力受 Milvus 版本限制，建库前应检查目标版本文档。

## 与 RAG Knowledge Agent 的联系

在知识库项目中，这一主题应作为独立能力或设计约束理解。实现时优先明确输入输出契约、数据来源、失败语义和可观测性，再决定是否引入额外组件。检索系统需要保留可追踪的文档标识和运行配置，避免只保存最终文本而丢失诊断信息。

## 建议验证

- 为正常输入、边界输入和失败场景准备测试样例。
- 记录关键参数、结果质量、延迟和资源消耗。
- 与当前基线方案对比，确认复杂度是否换来了可量化收益。

## 参考资料

- 官方文档：https://milvus.io/docs/schema-hands-on.md
