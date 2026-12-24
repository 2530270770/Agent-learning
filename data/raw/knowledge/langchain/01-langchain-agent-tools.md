# LangChain Agent、create_agent 与 Tool

## 1. Agent 的基本组成

Agent 可以理解为 Model + Harness。Model 负责理解输入、推理和选择下一步；Harness 提供系统提示、工具、执行循环、状态管理和中间件等运行机制。

LangChain 的 `create_agent` 提供 Agent 构建入口。Agent 通常运行在 LangGraph Runtime 之上。

## 2. Agent Loop

典型执行循环：

```text
用户消息
  -> Model
  -> 是否请求调用 Tool？
       | 是
       v
    Tool 执行
       |
       v
    Tool Result 回传给 Model
       |
       +---- 继续调用工具 / 推理
       |
       v
    最终回答
```

模型产生 Tool Call 并不意味着工具已经执行。运行时需要根据 Tool Name 和参数 Schema 找到对应实现，执行后再把 Tool Result 作为消息回传。

## 3. Tool 的设计

一个好的 Tool 应具备：
- 清晰的名称和描述，让模型知道何时调用。
- 明确的输入 Schema。
- 稳定、可序列化的输出。
- 明确的错误语义。
- 最小必要权限。
- 超时、资源限制和可观测日志。

Tool 描述会影响模型是否选择它，但描述不是安全边界。权限检查必须在服务端代码中执行。

## 4. RAG Tool 的职责边界

在知识库 Agent 中，`retrieve_information` 这样的 Tool 是 Agent 与 RAG Service 的接口。Tool 负责接收 Query、调用服务并组织可读结果；RAG Service 负责 Dense / Sparse / Hybrid 检索、融合和 Trace。不要把 Milvus Client 操作直接写进 Agent Prompt 或 Tool 函数。

## 5. Tool Error 与正常结果

需要区分：
- 没有找到相关知识。
- 参数无效。
- Milvus 不可用。
- Embedding Provider 失败。
- 检索超时。
- 内部程序错误。

基础设施故障不应伪装成“知识库没有相关内容”，否则模型可能错误地给出无依据答案。

## 6. Streaming

Agent 可以在最终答案完成前输出中间事件，例如模型消息、Tool Call、Tool Result 和状态更新。UI 或 CLI 应区分“模型正在请求工具”和“工具已经执行完成”。

## 参考资料

- LangChain Agents：https://docs.langchain.com/oss/python/langchain/agents
- LangChain Tools：https://docs.langchain.com/oss/python/langchain/tools
- LangChain Overview：https://docs.langchain.com/oss/python/langchain/overview
