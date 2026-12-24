# Parent-Child Retrieval 父子分块检索

## 核心概念

Parent-Child Retrieval 将文档组织为较大的 Parent Chunk 和较小的 Child Chunk。索引阶段只对 Child 建立向量索引；查询时先召回精确的 Child，再通过 parent_id 找回更完整的 Parent 内容。这样可以兼顾定位精度与生成上下文完整性。

## 实现要点与工程实践

Parent 与 Child 必须有稳定关联 ID；多个 Child 命中同一 Parent 时需要去重。Parent 太大会占用上下文预算，应限制最终注入数量。

## 与 RAG Knowledge Agent 的联系

在知识库项目中，这一主题应作为独立能力或设计约束理解。实现时优先明确输入输出契约、数据来源、失败语义和可观测性，再决定是否引入额外组件。检索系统需要保留可追踪的文档标识和运行配置，避免只保存最终文本而丢失诊断信息。

## 建议验证

- 为正常输入、边界输入和失败场景准备测试样例。
- 记录关键参数、结果质量、延迟和资源消耗。
- 与当前基线方案对比，确认复杂度是否换来了可量化收益。

## 参考资料

- 官方文档或原始论文：https://docs.langchain.com/oss/python/langchain/retrieval
