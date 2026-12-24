# Chunking Evaluation 分块策略评估

## 核心概念

Chunking Evaluation 比较不同 Chunk Size、Overlap 和切分策略对检索质量的影响。评估应关注相关 Chunk 是否被召回、答案所需上下文是否完整，以及重复片段是否过多。

## 实现要点与工程实践

切分策略改变后，Chunk ID 和索引内容通常也会变化，需要重建索引并记录配置版本。不要只比较 Chunk 数量或平均长度。

## 与 RAG Knowledge Agent 的联系

该主题可以作为知识库 Agent 的独立知识点。设计时应明确职责边界、配置项、失败语义和观测指标，并通过小规模实验验证，而不是仅凭理论判断是否引入。

## 建议验证

- 覆盖正常路径、边界条件和异常路径。
- 记录输入数据版本、配置、结果质量与延迟。
- 将实验结果与当前基线对比，保留可复现的配置。

## 参考资料

- 官方文档：https://docs.langchain.com/oss/python/integrations/splitters
