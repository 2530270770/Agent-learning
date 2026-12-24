# RAG Answer Evaluation 答案质量评估

## 核心概念

答案级评估关注生成结果是否忠实于 Context、是否回答问题以及是否覆盖必要事实。常见维度包括 Faithfulness、Answer Relevancy、Context Precision 和 Context Recall。检索指标与答案指标应分开报告。

## 实现要点与工程实践

LLM-as-a-Judge 可能受提示词、模型偏好和答案长度影响。应建立人工抽检集，记录评估模型版本，并分析不同 Query 类型上的误差。

## 与 RAG Knowledge Agent 的联系

在知识库项目中，这一主题应作为独立能力或设计约束理解。实现时优先明确输入输出契约、数据来源、失败语义和可观测性，再决定是否引入额外组件。检索系统需要保留可追踪的文档标识和运行配置，避免只保存最终文本而丢失诊断信息。

## 建议验证

- 为正常输入、边界输入和失败场景准备测试样例。
- 记录关键参数、结果质量、延迟和资源消耗。
- 与当前基线方案对比，确认复杂度是否换来了可量化收益。

## 参考资料

- 官方文档或原始论文：https://docs.ragas.io/en/stable/concepts/metrics/
