# Contextual Compression 上下文压缩

## 核心概念

Contextual Compression 在初次召回后提取与 Query 相关的句子或段落，减少无关文本进入 Prompt。压缩器可以是规则、LLM Extractor 或 Reranker。目标是降低上下文噪声和 Token 成本，而不是简单截断文本。

## 实现要点与工程实践

压缩可能删掉限定条件、否定词或关键步骤。应保留原始候选用于审计，并评估压缩前后的答案正确率和证据覆盖率。

## 与 RAG Knowledge Agent 的联系

在知识库项目中，这一主题应作为独立能力或设计约束理解。实现时优先明确输入输出契约、数据来源、失败语义和可观测性，再决定是否引入额外组件。检索系统需要保留可追踪的文档标识和运行配置，避免只保存最终文本而丢失诊断信息。

## 建议验证

- 为正常输入、边界输入和失败场景准备测试样例。
- 记录关键参数、结果质量、延迟和资源消耗。
- 与当前基线方案对比，确认复杂度是否换来了可量化收益。

## 参考资料

- 官方文档或原始论文：https://docs.langchain.com/oss/python/integrations/retrievers/contextual_compression
