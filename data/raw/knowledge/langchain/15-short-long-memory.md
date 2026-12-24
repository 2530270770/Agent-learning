# LangGraph Short-term 与 Long-term Memory

## 核心概念

Short-term Memory 通常通过 Thread State 和 Checkpointer 保存会话内状态；Long-term Memory 则通过 Store 等机制跨 Thread 保存用户或应用级信息。两者生命周期和访问范围不同。

## 实现要点与工程实践

长期记忆需要用户隔离、数据保留策略、删除能力和来源标记。不能把所有历史消息无限拼接到每次 Prompt。

## 与 RAG Knowledge Agent 的联系

在知识库项目中，这一主题应作为独立能力或设计约束理解。实现时优先明确输入输出契约、数据来源、失败语义和可观测性，再决定是否引入额外组件。检索系统需要保留可追踪的文档标识和运行配置，避免只保存最终文本而丢失诊断信息。

## 建议验证

- 为正常输入、边界输入和失败场景准备测试样例。
- 记录关键参数、结果质量、延迟和资源消耗。
- 与当前基线方案对比，确认复杂度是否换来了可量化收益。

## 参考资料

- 官方文档或原始论文：https://docs.langchain.com/oss/python/langgraph/add-memory
