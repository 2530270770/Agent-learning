# LangChain Text Splitters

## 核心概念

Text Splitter 将长文档切成适合 Embedding 和检索的片段。常见策略包括递归字符切分、Token 切分、Markdown 标题切分和代码结构切分。

## 实现要点与工程实践

chunk_size 的单位可能是字符或 Token，必须确认配置语义。切分后要检查标题路径、Overlap、空 Chunk 和 Chunk ID。

## 与 RAG Knowledge Agent 的联系

在知识库项目中，这一主题应作为独立能力或设计约束理解。实现时优先明确输入输出契约、数据来源、失败语义和可观测性，再决定是否引入额外组件。检索系统需要保留可追踪的文档标识和运行配置，避免只保存最终文本而丢失诊断信息。

## 建议验证

- 为正常输入、边界输入和失败场景准备测试样例。
- 记录关键参数、结果质量、延迟和资源消耗。
- 与当前基线方案对比，确认复杂度是否换来了可量化收益。

## 参考资料

- 官方文档：https://docs.langchain.com/oss/python/integrations/splitters
