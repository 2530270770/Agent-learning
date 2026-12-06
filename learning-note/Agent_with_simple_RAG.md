# Agent 执行流程与核心技术

## 1. 项目整体架构

本项目基于 **LangChain + LangGraph** 构建 Agent，使用 `create_agent()` 创建 Agent，通过工具调用实现天气查询和本地知识库检索，并使用 SQLite Checkpointer 实现多轮对话状态持久化。

整体架构如下：

```mermaid
flowchart TD
    A[用户输入] --> B[CLI 入口<br/>assistant_langchain.py]
    B --> C{运行模式}
    C -->|普通对话| D[Chat Model]
    C -->|Agent 模式| E[create_assistant_agent]

    E --> F[LangChain Agent]
    F --> G[LLM / Model Node]

    G --> H{是否需要调用工具}
    H -->|否| I[生成最终回答]
    H -->|是| J[Tool Node]

    J --> K{选择工具}
    K -->|天气查询| L[get_weather]
    K -->|知识库检索| M[retrieve_information]

    L --> N[ToolMessage]
    M --> N

    N --> G
    I --> O[流式输出]
    O --> P[用户看到回答]

    Q[SQLite Checkpointer] <--> F
    R[thread_id] --> Q
```

### 核心执行逻辑

1. 用户通过 CLI 输入问题。
2. 程序根据运行模式创建普通对话或 Agent。
3. Agent 将当前消息交给 LLM。
4. LLM 根据用户问题和工具描述，决定是否调用工具。
5. 如果需要工具，LLM 返回 Tool Call。
6. LangGraph 执行对应工具，并将结果封装成 `ToolMessage`。
7. 工具执行结果重新传递给 LLM。
8. LLM 根据工具结果生成最终回答。
9. 程序通过流式接口输出回答。
10. Checkpointer 根据 `thread_id` 保存和恢复图状态，实现跨轮对话。

---

## 2. Agent 详细执行流程

### 2.1 创建 Agent

核心代码位于：

`app/langchain_version/tools.py`

```python
def create_assistant_agent(
    streaming: bool = False,
    checkpointer=None,
):
    return create_agent(
        model=get_chat_model(streaming=streaming),
        tools=[
            get_weather,
            retrieve_information,
        ],
        checkpointer=checkpointer,
        system_prompt=SYSTEM_PROMPT,
    )
```

这里使用 LangChain 提供的 `create_agent()` 创建 Agent。

主要参数：

| 参数 | 作用 |
|---|---|
| model | 指定 Agent 使用的 LLM |
| tools | 注册 Agent 可以调用的工具 |
| checkpointer | 配置状态持久化 |
| system_prompt | 约束 Agent 的行为和回答方式 |

Agent 并不是简单地调用一次 LLM，而是根据模型返回的 Tool Call 决定是否执行工具，并根据工具执行结果继续调用模型。

### 2.2 Agent 工具调用流程

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant L as LLM
    participant T as Tool

    U->>A: 发送问题
    A->>L: messages + system_prompt + tools
    L-->>A: AIMessage / Tool Call

    alt 需要调用工具
        A->>T: 执行工具
        T-->>A: 返回工具结果
        A->>A: 封装为 ToolMessage
        A->>L: 携带工具结果再次调用
        L-->>A: 最终回答
    else 不需要调用工具
        L-->>A: 直接返回最终回答
    end

    A-->>U: 输出回答
```

需要理解的几个概念：

- **AIMessage**：模型返回的消息，可以包含普通文本，也可以包含 Tool Call。
- **Tool Call**：模型提出的工具调用请求，包含工具名称和参数。
- **ToolMessage**：工具执行后返回的结果。
- **Agent Loop**：模型判断是否调用工具、执行工具、再次调用模型的循环过程。

注意：工具调用决策由 LLM 生成，但工具的实际执行由 LangGraph 的工具执行流程完成。

### 2.3 项目实现的工具

目前注册了两个工具：

| 工具 | 功能 | 实现方式 |
|---|---|---|
| `get_weather` | 查询城市天气 | Python 字典模拟 |
| `retrieve_information` | 检索本地知识库 | FAISS 向量检索 |

工具使用 LangChain 的 `@tool` 装饰器定义：

```python
@tool
def retrieve_information(query: str) -> str:
    """在本地知识库中检索与用户问题相关的资料片段。"""

    results = get_retriever().retrieve(
        query,
        top_k=5,
        min_score=0.40,
    )

    results = limit_context_by_tokens(
        results,
        max_tokens=4000,
    )

    return format_context(results)
```

`@tool` 可以将普通 Python 函数转换为 LangChain Tool。

函数名称、参数和 Docstring 会提供给模型，帮助模型理解工具的用途和调用方式。

---

## 3. RAG 知识库检索流程

项目使用 FAISS 构建本地向量知识库，通过 Embedding 模型将文档转换为向量，再根据用户问题检索相关内容。

### 3.1 RAG 整体流程

```mermaid
flowchart TD
    A[原始知识文档] --> B[Document Loader]
    B --> C[文档解析]
    C --> D[RecursiveCharacterTextSplitter]
    D --> E[文本 Chunk]
    E --> F[Embedding Model]
    F --> G[文本向量]
    G --> H[FAISS Vector Store]
    H --> I[持久化保存]

    J[用户问题] --> K[retrieve_information Tool]
    K --> L[Query Embedding]
    L --> M[FAISS 相似度检索]
    H --> M
    M --> N[Top-K 检索结果]
    N --> O[相似度阈值过滤]
    O --> P[Token Budget 截断]
    P --> Q[格式化检索结果]
    Q --> R[返回 Agent]
    R --> S[LLM 结合上下文生成回答]
```

### 3.2 Embedding 适配器

核心代码位于：

`app/langchain_version/knowledge.py`

项目原本有自己的 Embedding 模型，为了接入 LangChain 的向量数据库接口，实现了 `ProjectEmbeddings` 适配器：

```python
class ProjectEmbeddings(Embeddings):

    def embed_documents(self, texts):
        return self.model.encode_documents(
            texts
        ).tolist()

    def embed_query(self, text):
        return self.model.encode_query(
            text
        )[0].tolist()
```

主要作用：

- `embed_documents()`：将多个文档转换为向量，用于知识库构建。
- `embed_query()`：将用户查询转换为向量，用于检索。

这是典型的适配器模式：将已有 Embedding 模型适配为 LangChain 所要求的统一接口。

### 3.3 FAISS 向量检索

项目通过 LangChain 的 FAISS 集成构建向量数据库：

```python
vector_store = FAISS.from_documents(
    documents,
    embeddings,
    normalize_L2=False,
    distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
)
```

检索时：

```python
results = vector_store.similarity_search_with_score(
    query,
    k=top_k,
)
```

核心参数：

| 参数 | 作用 |
|---|---|
| `top_k` | 返回最相关的 K 个文档 |
| `min_score` | 过滤低于指定阈值的结果 |
| `MAX_INNER_PRODUCT` | 使用内积作为向量距离度量策略 |

注意：内积不等同于余弦相似度。当前项目设置了 `normalize_L2=False`，因此不能直接把返回分数当作余弦相似度。阈值需要结合 Embedding 模型和实际检索效果进行验证。

### 3.4 Token Budget 控制

检索结果不能无限制地塞进 LLM 上下文，否则可能造成：

- Prompt 过长。
- Token 消耗增加。
- 上下文窗口不足。
- 无关信息干扰模型回答。

因此项目在工具返回结果前增加 Token Budget 控制：

```python
results = limit_context_by_tokens(
    results,
    max_tokens=4000,
)
```

整体思路：

1. 先进行 Top-K 检索。
2. 根据相关性过滤结果。
3. 计算检索上下文的 Token 使用量。
4. 超过预算时截断后续内容。
5. 将控制后的内容交给 Agent。

这样可以在保留相关知识的同时控制上下文长度。

### 3.5 知识来源引用

检索结果会被格式化为带编号的资料：

```text
[资料1]
来源：xxx.md
章节：xxx
内容：...

[资料2]
来源：xxx.pdf
页码：12
内容：...
```

系统提示词要求模型根据检索资料回答，并尽可能引用对应资料编号。

这种方式可以让回答具有一定的可追溯性。

需要注意：提示词要求引用并不等于程序已经验证引用正确性。如果要进一步提高可靠性，还需要增加引用编号和来源内容的一致性校验。

---

## 4. 多轮对话与 Checkpointer

项目使用 LangGraph 的 SQLite Checkpointer 实现跨轮对话状态持久化。

核心代码位于：

`scripts/assistant_langchain.py`

```python
with SqliteSaver.from_conn_string(
    str(CHECKPOINT_DB_PATH)
) as checkpointer:

    checkpointer.setup()

    agent = create_assistant_agent(
        streaming=True,
        checkpointer=checkpointer,
    )
```

### 4.1 thread_id 的作用

调用 Agent 时传入：

```python
config = {
    "configurable": {
        "thread_id": thread_id,
    }
}
```

每个 `thread_id` 对应一条独立的状态持久化线程。

```mermaid
flowchart TD
    A[用户输入] --> B[Agent]
    B --> C{根据 thread_id 查找状态}

    C -->|存在历史状态| D[恢复历史 Graph State]
    C -->|不存在| E[初始化状态]

    D --> F[执行 Agent]
    E --> F

    F --> G[更新 messages]
    G --> H[保存 Checkpoint]
    H --> I[返回回答]
```

### 4.2 Checkpointer 保存什么？

本项目没有自行定义 `AgentState`，而是使用 `create_agent()` 提供的默认状态结构。

其中最重要的是 `messages`，它保存对话过程中产生的消息，例如：

```python
[
    {
        "role": "user",
        "content": "北京天气怎么样？",
    },
    AIMessage(
        content="",
        tool_calls=[...],
    ),
    ToolMessage(
        content="多云，气温 12℃，湿度 35%",
        tool_call_id="...",
    ),
    AIMessage(
        content="北京今天多云，气温 12℃。",
    ),
]
```

Checkpointer 会保存图执行过程中需要持久化的状态快照，而不只是单独保存一份聊天文本。

因此：

- 同一个 `thread_id`：可以恢复之前的对话状态。
- 不同的 `thread_id`：相互隔离。
- 重启程序后：可以从 SQLite 恢复对应线程的状态。

**Checkpointer 不等于上下文压缩器。**

它解决的是状态持久化问题，并不会自动总结历史消息、删除旧消息或保证上下文永远不超长。上下文管理仍然需要额外设计。

---

## 5. 流式输出机制

项目使用 LangGraph 的 `stream()` 接口：

```python
for mode, chunk in agent.stream(
    {"messages": messages},
    config=config,
    stream_mode=["messages", "updates"],
):
    if mode == "messages":
        message, metadata = chunk
        yield "message", message, metadata

    elif mode == "updates":
        yield "update", chunk, {}
```

这里同时使用了两种流式模式。

### 5.1 messages 模式

用于获取模型生成的消息块。

主要用途：

- 实现逐 Token 输出。
- 获取模型生成的文本。
- 根据 metadata 判断消息来自哪个节点。

项目中通过：

```python
if metadata.get("langgraph_node") == "model":
    print(_message_text(message), end="", flush=True)
```

实现模型文本的实时输出。

### 5.2 updates 模式

用于获取图节点执行后的状态更新。

主要用途：

- 观察 Agent 的执行过程。
- 识别模型产生的工具调用。
- 获取工具执行结果。

项目通过 `_print_agent_update()` 处理这些事件。

例如：

```text
用户：北京天气怎么样？

Agent：正在调用 get_weather

Tool：多云，气温 12℃，湿度 35%

Agent：北京今天多云，气温 12℃，湿度 35%。
```

两种模式的区别：

| 模式 | 关注点 | 典型用途 |
|---|---|---|
| `messages` | 消息生成过程 | 实时输出模型文本 |
| `updates` | 图节点状态变化 | 观察工具调用和执行结果 |

---

## 6. 最值得学习的技术

按照学习价值和实际项目应用价值，建议重点掌握以下技术。

### 6.1 Agent Tool Calling

**重要程度：★★★★★**

这是 Agent 区别于普通 LLM 对话的重要能力。

需要掌握：

- 如何定义工具。
- 如何向模型注册工具。
- 模型如何决定调用哪个工具。
- Tool Call 的数据结构。
- 工具执行结果如何通过 ToolMessage 返回模型。
- 为什么工具执行后通常还需要再次调用 LLM。

面试回答：

> Tool Calling 的核心是让模型根据工具描述和用户问题生成结构化的工具调用请求。模型本身并不直接执行 Python 函数，而是由 Agent 框架解析 Tool Call、执行对应工具，再将结果封装为 ToolMessage 传回模型，最终由模型生成自然语言回答。

### 6.2 LangGraph 状态管理与 Checkpointer

**重要程度：★★★★★**

需要掌握：

- Graph State 的作用。
- messages 如何在节点之间传递。
- Agent 如何通过状态维护上下文。
- Checkpointer 如何保存状态快照。
- thread_id 如何区分不同会话。
- 如何实现跨轮、跨进程恢复。

面试回答：

> LangGraph 使用 State 在节点之间传递执行数据。对于对话 Agent，messages 通常是核心状态字段。Checkpointer 可以将图执行过程中的状态快照持久化到 SQLite 等存储中，通过 thread_id 定位对应的会话线程，从而实现跨轮对话和状态恢复。它解决的是状态持久化问题，而不是自动完成上下文压缩。

### 6.3 RAG 检索增强生成

**重要程度：★★★★★**

需要掌握：

- 文档加载与解析。
- Chunk 切分。
- Embedding 向量化。
- FAISS 向量检索。
- Top-K 检索。
- 相似度阈值过滤。
- Token Budget 控制。
- 来源引用与可追溯性。

面试回答：

> RAG 的基本流程是先将文档切分成 Chunk，通过 Embedding 模型将其转换为向量并存入 FAISS。用户提问时，将 Query 转换为向量进行相似度检索，取回相关文档，再将检索结果作为上下文交给 LLM 生成回答。本项目还增加了相似度过滤和 Token Budget 控制，避免无关或过长的上下文进入模型。

### 6.4 流式输出与事件处理

**重要程度：★★★★☆**

需要掌握：

- `agent.stream()` 的使用。
- `messages` 和 `updates` 的区别。
- 如何识别模型消息和工具调用事件。
- 如何实现 Token 级别的输出。
- 如何在前端展示 Agent 执行过程。

面试回答：

> LangGraph 提供了不同粒度的流式事件。messages 模式主要用于获取模型生成的消息块，updates 模式用于获取图节点执行后的状态更新。项目同时订阅这两种事件，实现模型文本实时输出和工具执行过程展示。

### 6.5 LangChain 组件适配与向量数据库集成

**重要程度：★★★★☆**

项目通过 `ProjectEmbeddings` 将原有 Embedding 模型适配为 LangChain 的 `Embeddings` 接口。

值得学习：

- 适配器模式。
- LangChain 标准接口。
- Embedding 模型的文档与 Query 编码区别。
- FAISS 向量数据库的构建、保存和加载。
- 第三方组件的集成方式。

面试回答：

> 为了复用已有的 Embedding 模型，项目实现了一个继承 LangChain Embeddings 的适配器，将原模型的文档编码和查询编码接口映射到 LangChain 的标准接口。这样既保留了原有模型能力，又能直接使用 LangChain 的 FAISS 集成。

### 6.6 Token Budget 与上下文管理

**重要程度：★★★★☆**

需要掌握：

- Token 与字符数的区别。
- Prompt Token 的构成。
- 历史消息增长问题。
- RAG 检索结果的长度控制。
- 上下文窗口限制。
- 历史消息总结、裁剪和保留策略。

面试回答：

> Agent 的上下文不仅包括用户问题，还包括 System Prompt、历史消息、工具调用记录和 RAG 检索结果。如果不做管理，多轮对话会不断增加 Token 消耗。本项目对检索结果增加 Token Budget 限制，后续还可以扩展历史消息裁剪和摘要机制。

---

## 7. 项目目前的不足与后续优化方向

目前项目已经实现了 Agent 基础执行、工具调用、RAG 检索、流式输出和 Checkpointer 持久化，但仍有一些可以深入优化的地方。

| 方向 | 当前情况 | 后续优化 |
|---|---|---|
| 工具调用 | 已实现天气和知识库工具 | 增加真实 API、工具异常处理 |
| 天气查询 | 使用 Python 字典模拟 | 接入真实天气 API |
| RAG | FAISS + Top-K | 增加 Reranker 重排序 |
| 检索质量 | 使用固定相似度阈值 | 优化阈值、召回率和准确率 |
| 上下文管理 | 对检索结果进行 Token 限制 | 增加历史消息裁剪和摘要 |
| Checkpointer | SQLite 持久化 | 研究自定义 State 和长期记忆 |
| 引用能力 | Prompt 要求引用来源 | 增加引用正确性校验 |
| Agent 可观测性 | 支持 messages 和 updates | 增加耗时、Token 和工具调用统计 |
| 工具可靠性 | 基础工具执行流程 | 增加超时、重试、异常和权限控制 |

注意：FAISS 加载使用了 `allow_dangerous_deserialization=True`，只应加载可信来源的本地索引文件，不能直接加载不可信的索引文件。

---

## 8. 项目面试介绍

可以按照下面的方式介绍项目：

> 我实现了一个基于 LangChain 和 LangGraph 的知识库 Agent，主要包含工具调用、RAG 检索、流式输出和多轮对话状态持久化几个模块。
>
> 在 Agent 层，我使用 `create_agent()` 创建 Agent，并通过 `@tool` 注册天气查询和知识库检索工具。模型根据用户问题自主决定是否调用工具，LangGraph 负责执行工具并将结果通过 ToolMessage 返回模型，形成完整的工具调用闭环。
>
> 在 RAG 层，我使用 Embedding 模型将文档转换为向量，使用 FAISS 构建本地向量数据库。检索时采用 Top-K 相似度检索，并增加相似度过滤和 Token Budget 控制，减少无关上下文和 Token 消耗。同时通过格式化检索结果保留文档来源和页码信息。
>
> 在对话管理层，我使用 LangGraph Checkpointer 和 SQLite 持久化图状态，通过 thread_id 区分不同会话，实现跨轮对话状态恢复。
>
> 此外，我使用 LangGraph 的 messages 和 updates 两种流式事件，分别实现模型文本的实时输出和 Agent 工具执行过程的展示。

---

## 9. 推荐学习顺序

如果要真正掌握这个项目，而不是只会使用框架 API，建议按照以下顺序学习：

1. **Tool Calling 原理**：理解 AIMessage、Tool Call、ToolMessage 以及工具执行闭环。
2. **LangGraph State**：理解状态如何在 Model Node 和 Tool Node 之间传递。
3. **Checkpointer**：理解 checkpoint、thread_id 和状态恢复。
4. **RAG 原理**：理解 Chunk、Embedding、FAISS 和相似度检索。
5. **检索优化**：理解 Top-K、阈值过滤、Reranker 和召回率。
6. **上下文管理**：理解 Token Budget、历史消息裁剪和摘要。
7. **流式事件**：理解 messages、updates 和 Agent 执行过程的可观测性。

**核心目标：不仅能使用 LangChain/LangGraph 搭建 Agent，还要能够解释 Agent 内部的状态流转、工具调用机制、RAG 检索链路和上下文管理策略。**