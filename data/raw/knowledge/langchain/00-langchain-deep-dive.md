# LangChain 与 LangGraph 深度工程指南

## 1. LangChain 的定位

LangChain 是构建 LLM 应用的组件与运行时生态。它提供 Model、Prompt、Message、Document、Retriever、Tool、Runnable、Output Parser 等抽象。它的价值在于统一组件接口、组合调用链和管理运行时行为，而不是替开发者自动设计正确的 RAG 或 Agent 架构。

理解 LangChain 时应先区分三个层次：底层模型与外部服务；LangChain 的组件抽象；应用自己的业务服务。业务代码不应把所有逻辑都塞进一个 Chain 或 Agent。清晰的分层可以让模型供应商、向量数据库和检索算法替换时不必重写整个系统。

## 2. Message 与 Prompt

Chat Model 通常接收结构化消息，而不只是一个字符串。常见角色包括 system、human、assistant 和 tool。Tool Call 需要保留调用 ID、工具名称和参数；工具执行结果应以匹配的 Tool Message 返回。若丢失调用关联，模型可能无法正确理解工具结果，甚至触发消息协议错误。

Prompt Template 将变量和固定指令组合成消息。变量应有明确 Schema，输入内容应进行边界校验。检索到的文档是外部数据，不应直接当作高优先级指令。Prompt 中应明确说明证据如何使用、证据不足时如何回答、引用格式如何生成。

## 3. Runnable 与 LCEL

Runnable 是 LangChain 组件组合的重要接口。常见操作包括 invoke、batch、stream 和 ainvoke 等。LCEL 使用管道式组合表达数据流，适合将 Prompt、Model、Parser 等步骤连接起来。

Runnable 的输入输出结构需要保持可预测。串联组件时，前一步的输出必须符合后一步的输入 Schema。并行 Runnable 可以执行相互独立的分支，但要注意共享资源、异常传播和并发限制。stream 与 invoke 的语义不同，流式输出不一定代表最终结构化结果已经完成。

## 4. Document 与 Retriever

Document 通常包含 page_content 和 metadata。page_content 保存可检索正文，metadata 保存来源、页码、章节、文档 ID、Chunk ID 和权限等信息。不要把所有元数据拼入正文，也不要在返回时丢弃来源字段。

Retriever 的核心职责是接收 Query 并返回相关 Document。它不应承担索引构建、文档版本管理和业务权限的全部职责。对于复杂系统，可以定义自己的 Retriever Protocol，并用适配器封装 FAISS、Milvus 或其他后端。

## 5. Loader、Text Splitter 与 Embeddings

Loader 负责从文件或外部系统加载内容。不同格式的解析质量不同，尤其 PDF、HTML 和代码。Loader 输出后应先检查文本质量和元数据，再进入切块流程。

Text Splitter 负责将文档切成适合检索的单元。递归切分器通常优先保留自然分隔符，但它不理解所有领域语义。对于 Markdown，应保留标题路径；对于代码，应尽量按类、函数和语法边界切分。Chunk Size 和 Overlap 需要结合模型 token 长度与检索评估决定。

Embeddings 抽象统一文本到向量的接口，但不同模型可能有不同维度、归一化和 Query/Document 指令。模型版本应纳入索引元数据，不能在同一向量空间中混用不兼容的 Embedding。

## 6. VectorStore 抽象与后端适配

VectorStore 负责向量记录的写入、删除和相似度查询。业务层应避免直接依赖某个数据库 SDK。可以定义 VectorRecord、VectorSearchHit 和 VectorStore Protocol：写入接口接收已计算向量和元数据；搜索接口接收 Query Vector、top_k 和 filters；返回统一 Hit。

Query Embedding 属于 EmbeddingModel，检索策略属于 Retriever，数据库访问属于 VectorStore。把这些职责混在一个类中，会造成测试困难和依赖耦合。工厂负责组装具体实现，但服务层最好依赖抽象接口。

## 7. Tool 与 create_agent

Tool 把一个函数暴露给 Agent。工具输入应使用明确 Schema，描述参数含义、边界和返回内容。工具名称和描述会影响模型选择，因此要准确、简洁并区分职责。

create_agent 一类高层接口可以快速构建工具调用 Agent，但并不会自动解决工具安全、状态管理、重试、预算和业务授权。对于复杂工作流，需要了解底层消息结构、Agent State 和执行过程，不能只把 Agent 当作黑盒。

## 8. LangGraph State 与 Persistence

LangGraph 以图结构表达节点、边和条件路由。State 是节点间传递的共享数据结构。节点应只更新自己负责的字段，并避免无意覆盖其他节点状态。State Schema 需要稳定、可序列化，并考虑版本演进。

Persistence/Checkpoint 允许保存执行状态，使对话或工作流能够恢复。Thread ID 用于关联持续状态；Checkpoint 记录某个执行点的状态。持久化并不等于所有外部副作用都可以自动回滚。若一个节点已经发送邮件或写入数据库，恢复执行时必须有幂等策略，避免重复执行。

## 9. Streaming 与 Callbacks

Streaming 可以让用户更早看到输出，但要区分 Token Stream、Message Stream、Tool Event 和最终结果。工具调用可能在流式输出中以结构化事件出现，不能把参数 JSON 当作普通文本展示给用户。

Callbacks 可用于记录模型调用、工具调用和链路事件。生产环境中要避免把 API Key、个人数据和完整敏感 Prompt 写入日志。Callback 还应避免阻塞主调用路径。

## 10. Structured Output 与 Middleware

Structured Output 将模型输出约束为 Pydantic 或 JSON Schema 等结构。结构化输出仍可能失败，因此需要解析错误、有限修复和最终失败处理。不能无限重试模型生成。

Middleware 可在模型调用或 Agent 执行前后加入策略，例如日志、权限检查、模型路由、限流和内容检查。Middleware 应保持职责单一，并明确异常是否中断执行。

## 11. Human-in-the-loop

对于发送邮件、创建工单、删除数据、付款等有副作用的动作，应设计审批节点。审批信息应包括将执行的动作、目标对象、关键参数和风险。审批通过后应执行同一份经过校验的动作参数，不能在审批后由模型悄悄改写目标。

## 12. 测试与版本管理

对 Runnable、Retriever、Tool 和 State 节点分别进行单元测试。使用 Fake Model、Fake VectorStore 和 Fake Tool 降低外部依赖。集成测试验证真实服务连接、Schema、消息协议和错误处理。端到端测试验证完整任务。

LangChain 版本更新可能影响接口、消息格式和 Agent 行为。应锁定依赖版本，记录 Prompt 版本、模型版本和索引版本。升级时执行兼容性测试，而不是仅凭 import 成功判断可用。
