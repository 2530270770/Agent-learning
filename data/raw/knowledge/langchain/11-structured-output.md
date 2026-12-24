# LangChain Structured Output 结构化输出

## 核心概念

Structured Output 让模型按指定 Schema 返回结构化结果，常见目标是 Pydantic Model、TypedDict 或 JSON Schema。它适用于分类、抽取、路由和 API 参数生成。

## 实现要点与工程实践

Schema 约束不能代替业务校验。需要处理模型拒绝、字段缺失、类型错误和 Provider 不支持原生结构化输出的情况。

## 与 RAG Knowledge Agent 的联系

在知识库项目中，这一主题应作为独立能力或设计约束理解。实现时优先明确输入输出契约、数据来源、失败语义和可观测性，再决定是否引入额外组件。检索系统需要保留可追踪的文档标识和运行配置，避免只保存最终文本而丢失诊断信息。

## 建议验证

- 为正常输入、边界输入和失败场景准备测试样例。
- 记录关键参数、结果质量、延迟和资源消耗。
- 与当前基线方案对比，确认复杂度是否换来了可量化收益。

## 参考资料

- 官方文档：https://docs.langchain.com/oss/python/langchain/structured-output
