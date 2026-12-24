# LangChain Expression Language（LCEL）

## 核心概念

LCEL 使用管道和组合原语表达 Runnable 流程，例如 Prompt 到 Model 再到 Parser。它支持流式输出、并行分支和配置传递，适合构建确定性的 LLM Chain。

## 实现要点与工程实践

LCEL Chain 与 Agent Loop 不同：Chain 通常按预设结构执行，Agent 会根据模型输出动态选择工具或下一步。

## 与 RAG Knowledge Agent 的联系

在知识库项目中，这一主题应作为独立能力或设计约束理解。实现时优先明确输入输出契约、数据来源、失败语义和可观测性，再决定是否引入额外组件。检索系统需要保留可追踪的文档标识和运行配置，避免只保存最终文本而丢失诊断信息。

## 建议验证

- 为正常输入、边界输入和失败场景准备测试样例。
- 记录关键参数、结果质量、延迟和资源消耗。
- 与当前基线方案对比，确认复杂度是否换来了可量化收益。

## 参考资料

- 官方文档：https://docs.langchain.com/oss/python/langchain/runnables
