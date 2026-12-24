# LangGraph Persistence：Checkpoint、Thread 与 Store

## 1. 为什么 Agent 需要持久化

多轮 Agent 不能只依赖一次函数调用中的内存状态。用户可能在不同请求之间继续对话，执行过程可能被中断，也可能需要人工审批后恢复。持久化层负责保存可恢复的执行状态。

## 2. Thread 与 thread_id

Thread 表示一条持续的会话或执行状态作用域。调用 Agent 时传入稳定的 `thread_id`，Checkpointer 就可以把同一 Thread 的状态关联起来。不同 Thread 应使用不同 ID，避免会话状态串线。

## 3. Checkpointer

Checkpointer 保存 Graph State 的 Checkpoint，常用于：
- 同一会话的短期消息历史。
- 中断后恢复执行。
- Human-in-the-loop 暂停与继续。
- 故障恢复和状态检查。

开发时可以使用内存 Checkpointer，但进程重启后内存状态会丢失。需要跨重启持久化时，应选择 SQLite 或 PostgreSQL 等持久化实现。

## 4. Store

Store 用于保存跨 Thread 的应用级数据，例如用户偏好或共享记忆。它与 Checkpointer 的职责不同：

| 比较项 | Checkpointer | Store |
|---|---|---|
| 保存内容 | Graph State 快照 | 应用定义的键值数据 |
| 作用范围 | 单个 Thread | 可跨 Thread |
| 典型用途 | 对话状态、恢复执行 | 长期记忆、共享数据 |

## 5. 项目中的会话恢复

如果 Agent 使用 SQLite Checkpointer，需要确保：
- 每次启动使用相同数据库文件路径。
- 继续同一会话时使用原来的 thread_id。
- 不同用户或会话使用隔离的 thread_id。
- Checkpoint 数据结构升级时考虑兼容性。
- 不要把 Checkpoint 当作业务数据库或完整 Run/Event 审计日志。

## 6. 重要区别

- Message：对话中的一条消息。
- Thread：一段持续会话的状态作用域。
- Checkpoint：某个时刻的 Graph State 快照。
- Store：跨 Thread 的应用数据存储。
- Run / Event：在更完整的后端架构中用于表示一次执行及其事件流，不能简单等同于 Checkpoint。

## 参考资料

- LangGraph Persistence：https://docs.langchain.com/oss/python/langgraph/persistence
- LangGraph Overview：https://docs.langchain.com/oss/python/langgraph/overview
