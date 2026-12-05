# 智能文本处理助手（Intelligent Text Processing Assistant）

一个基于 Python 和大语言模型 API 构建的智能文本处理助手，支持文本摘要、文本分类、关键词提取、新闻信息抽取和流式对话。

项目采用分层设计，将大模型调用、业务任务、数据结构和命令行交互解耦，重点实践大模型应用开发中的 API 封装、结构化输出、Pydantic 数据校验、异常处理、自动修复和流式响应。

## 1. 项目功能

| 功能 | 说明 |
|---|---|
| 文本摘要 | 提取文本核心信息，生成精简摘要 |
| 文本分类 | 对客户反馈进行分类，返回类别、置信度和判断理由 |
| 关键词提取 | 从文本中提取核心关键词 |
| 新闻信息抽取 | 提取新闻主体、时间、地点和事件 |
| JSON 结构化输出 | 使用 Pydantic 对模型输出进行类型和字段校验 |
| 自动修复 | 结构化输出校验失败时，向模型发起一次修复请求 |
| 流式对话 | 通过 Streaming API 逐步输出回答，并保留多轮对话上下文 |
| 统一 API 封装 | 统一管理模型请求、异常处理、重试和调用日志 |

## 2. 技术栈

- Python 3.14+
- OpenAI Python SDK
- Pydantic v2
- Pydantic Settings
- python-dotenv
- pytest
- Ruff
- uv

## 3. 项目结构

```text
kb-pa/
├── app/
│   ├── __init__.py
│   ├── config.py          # 环境变量和配置管理
│   ├── llm.py             # 统一大模型 API 调用层
│   ├── logger.py          # 日志配置
│   ├── schemas.py         # Pydantic 数据模型
│   ├── tasks.py           # 文本处理业务任务
│   ├── prompt.py          # 早期 Prompt 实验
│   └── promptstruct.py    # 新闻信息抽取评估
│
├── scripts/
│   └── assistant.py       # 命令行入口
│
├── tests/
│   └── test_tasks.py      # 业务任务单元测试
│
├── data/
│   └── raw/
│       └── sample.txt     # 示例文本
│
├── eval/
│   └── datasets/          # 评估数据集
│
├── .env                   # 本地 API 配置（不提交）
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## 4. 环境配置

### 4.1 安装 uv

如果尚未安装 uv，可以参考官方文档：

https://docs.astral.sh/uv/

### 4.2 安装项目依赖

克隆项目：

```bash
git clone https://github.com/2530270770/Agent-learning.git
cd Agent-learning
```

切换到开发分支：

```bash
git checkout feature/llm-client-refactor
```

同步项目依赖：

```bash
uv sync
```

项目要求 Python 3.14 或更高版本。

### 4.3 配置 API Key

在项目根目录创建 `.env` 文件：

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.example.com/v1
LLM_MODEL=your_model_name

LLM_THINKING_ENABLED=false

APP_ENV=dev
LOG_LEVEL=INFO
```

配置说明：

| 环境变量 | 说明 |
|---|---|
| `OPENAI_API_KEY` | 模型服务 API Key |
| `OPENAI_BASE_URL` | API 服务地址，使用服务商提供的兼容接口地址 |
| `LLM_MODEL` | 模型名称 |
| `LLM_THINKING_ENABLED` | 是否启用模型思考模式 |
| `APP_ENV` | 应用运行环境 |
| `LOG_LEVEL` | 日志级别 |

注意：

1. 请根据模型服务商提供的信息填写 API 地址和模型名称。
2. 不要将真实 API Key 上传到 GitHub。
3. `.env` 应加入 `.gitignore`。

## 5. 使用方法

所有命令均在项目根目录执行。

### 5.1 文本摘要

从文件读取文本并生成摘要：

```bash
uv run python -m scripts.assistant \
    --task summary \
    --file data/raw/sample.txt
```

直接输入文本：

```bash
uv run python -m scripts.assistant \
    --task summary \
    --text "人工智能正在改变软件开发行业。"
```

### 5.2 文本分类

对客户反馈进行分类：

```bash
uv run python -m scripts.assistant \
    --task classify \
    --text "物流很慢，包装破损，联系客服后一直没有得到回复，我希望尽快退款。"
```

输出示例：

```json
{
  "category": "售后问题",
  "confidence": 0.9,
  "reason": "核心诉求是退款，物流和客服问题为次要"
}
```

支持的分类：

- 产品问题
- 订单问题
- 售后问题
- 其他问题

### 5.3 关键词提取

```bash
uv run python -m scripts.assistant \
    --task keywords \
    --text "近年来，随着深度学习、大规模数据集和 GPU 算力的发展，大语言模型取得了显著进展。"
```

输出示例：

```json
{
  "keywords": [
    "深度学习",
    "大语言模型",
    "GPU算力",
    "大规模数据集"
  ]
}
```

### 5.4 新闻信息抽取

```bash
uv run python -m scripts.assistant \
    --task extract \
    --text "2026年11月28日，人工智能公司星云科技在北京发布了新一代大语言模型星云LLM。"
```

输出示例：

```json
{
  "name": "星云科技",
  "time": "2026年11月28日",
  "location": "北京",
  "event": "星云科技在北京发布了新一代大语言模型星云LLM。"
}
```

### 5.5 流式对话

启动交互式对话：

```bash
uv run python -m scripts.assistant --chat
```

输入问题：

```text
你：什么是大语言模型？

助手：大语言模型是一类基于大量文本数据训练的……
```

支持连续多轮对话。

输入 `exit` 或 `quit` 退出。

### 5.6 标准输入

程序还支持从标准输入读取文本。

Windows CMD 示例：

```cmd
type data\raw\sample.txt | uv run python -m scripts.assistant --task summary
```

## 6. 项目架构

项目采用分层结构：

```text
             用户输入
                |
                v
       scripts/assistant.py
          命令行交互层
                |
                v
          app/tasks.py
           业务任务层
                |
         +------+------+
         |      |      |
         v      v      v
       摘要   分类   信息抽取
         |      |      |
         +------+------+
                |
                v
          app/schemas.py
          Pydantic 校验
                |
                v
            app/llm.py
          统一模型调用层
                |
                v
          LLM API Service
```

### 6.1 统一模型调用层

`app/llm.py` 负责封装模型 API 请求。

主要能力：

- 统一模型请求入口。
- 支持普通模型调用。
- 支持有限次数的网络错误重试。
- 记录请求耗时、Token 用量和结束原因等日志信息。
- 支持流式响应。
- 避免普通请求和 SDK 内置重试机制叠加。

普通请求仅对可恢复的网络错误、限流错误及部分服务端错误进行重试。

流式请求不自动重试，避免已经输出部分内容后重新请求导致文本重复。

### 6.2 业务任务层

`app/tasks.py` 负责实现具体文本处理任务。

主要函数：

```python
summarize(text)
classify(text)
extract_keywords(text)
extract_news(text)
```

业务任务不直接管理底层 HTTP 请求，而是统一调用 `app/llm.py`。

### 6.3 结构化输出与数据校验

`app/schemas.py` 使用 Pydantic 定义数据结构：

- `ClassificationResult`
- `KeywordResult`
- `NewsInfo`

通过字段类型、取值范围和长度约束保证模型输出符合预期。

例如：

```python
confidence: float = Field(ge=0, le=1)
```

确保分类置信度在 0 到 1 之间。

对于结构化输出：

1. 请求模型生成 JSON。
2. 使用 `model_validate_json()` 解析并校验。
3. 如果校验失败，将错误信息和原始输出反馈给模型。
4. 最多进行一次修复。
5. 如果仍然失败，抛出明确的结构化输出异常。

### 6.4 流式响应

流式对话使用模型服务提供的 Streaming API。

通过迭代器逐步获取文本片段：

```python
for chunk in stream_chat(messages):
    print(chunk, end="", flush=True)
```

同时在 CLI 层维护对话消息列表，将历史用户消息和助手回答加入上下文，实现多轮对话。

## 7. 测试

项目使用 pytest 进行自动化测试。

运行全部测试：

```bash
uv run pytest -v
```

运行指定测试：

```bash
uv run pytest -v tests/test_tasks.py
```

检查代码规范：

```bash
uv run ruff check app tests scripts
```

测试设计原则：

- 使用 Mock 替代真实模型请求。
- 不依赖网络和真实 API Key。
- 验证业务逻辑、结构化输出校验和异常处理。
- 验证模型输出截断、空响应和自动修复等边界情况。

真实 API 功能验证则通过 CLI 命令单独执行。

## 8. 项目实践与收获

通过本项目实践了以下大模型应用开发技术：

1. **大模型 API 封装**：理解 HTTP、OpenAI SDK 与业务应用之间的关系。
2. **Prompt Engineering**：针对摘要、分类、关键词提取和信息抽取设计不同 Prompt。
3. **结构化输出**：使用 Pydantic 将非确定性的模型输出转换为受约束的数据结构。
4. **异常处理与重试**：区分网络异常、服务端异常和模型输出校验异常。
5. **自动修复机制**：利用校验错误反馈引导模型修复不符合要求的 JSON。
6. **流式响应**：理解 Streaming API、迭代器和多轮对话上下文管理。
7. **工程化实践**：使用 uv 管理依赖，使用 pytest 编写自动化测试，使用 Ruff 检查代码规范。

## 9. 后续改进方向

- 增加更多结构化抽取任务。
- 支持批量文件处理。
- 增加模型调用成本和 Token 用量统计。
- 增加不同模型之间的效果与延迟对比。
- 增加更完善的 CLI 集成测试。
- 支持更多模型服务商和模型配置。

---

**项目地址：** https://github.com/2530270770/Agent-learning

**原生实现基线分支：** `feature/llm-client-refactor`

## 10. RAG 检索评估（RAG Evaluation）

项目提供离线检索评估流程，用于在调整 Embedding、Chunk 切分、Top-K 或相似度阈值前后，使用同一份人工标注数据比较检索质量。评估过程只调用本地 Embedding 模型和 FAISS，不调用 LLM API。

指标	                解决的问题	                                直观理解
Recall@K	        相关资料有没有被找出来？	        Top-K 里有没有正确资料
Precision@K	找出来的资料有多少是相关的？	Top-K 里有多少结果有用
MRR	        第一个正确结果排得靠不靠前？	正确资料出现得越早越好

### 10.1 评估数据集

数据集位于 `eval/datasets/rag_qa.jsonl`，每行是一条 JSON：

```json
{
  "id": "scholarship-001",
  "query": "奖学金的申请条件是什么？",
  "relevant_items": [
    {"source": "data/raw/knowledge/奖学金管理办法.pdf", "page": 2}
  ]
}
```

字段说明：

- `id`：样本标识，便于定位评估结果。
- `query`：模拟用户提出的问题。
- `relevant_items`：人工标注的相关资料。每项必须包含 `source`，可选 `page`（PDF 页码）和 `section`（Markdown 章节路径）。
- `source` 必须与知识库 metadata 中的路径一致。建议使用相对于项目根目录的路径，并统一使用正斜杠。

仓库中的 JSONL 当前是标注模板。**运行评估前，先把其中的 TODO 路径替换成真实知识库文件路径，并根据问题补充相关页码或章节。** 不要把模型检索出来的 Top-K 结果直接当作相关答案标注，否则会造成评估数据泄漏。

### 10.2 指标定义

- **Precision@K**：Top-K 检索结果中，命中的去重来源/页码/章节单元占比。相同来源、页码和章节下的多个 Chunk 只计为一个单元。
- **Recall@K**：Top-K 检索结果覆盖的人工标注相关资料数，占全部相关资料数的比例。
- **MRR（Mean Reciprocal Rank）**：对每条 Query，找到第一个相关结果的排名 (rank)，计算 (1/rank)，再对所有 Query 求平均。第一个结果就相关时为 1；第二个结果才相关时为 0.5；没有命中时为 0。

评估脚本对每条 Query 计算指标，再对 Query 做宏平均（每条 Query 权重相同）。当前标注支持来源级、PDF 页级和 Markdown 章节级；来源级标注更粗，建议尽量补充 page/section。

### 10.3 运行评估

先构建知识库（如果尚未构建或原始文档已变化）：

```bash
uv run python -m scripts.build_knowledge_base
```

运行默认的 K 值 1、3、5：

```bash
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5
```

指定数据集、K 值和最低相似度阈值：

```bash
uv run python -m scripts.evaluate_retrieval --dataset eval/datasets/rag_qa.jsonl --top-k 3 5 10 --min-score 0.2
```

输出包括每条 Query 的 Top-K 命中资料，以及汇总的 Precision@K、Recall@K 和 MRR。评估数据集必须先完成人工标注；脚本会拒绝仍包含 TODO 的样本。

### 10.4 测试

只运行指标和数据集加载测试：

```bash
uv run pytest -v tests/test_retrieval_metrics.py tests/test_evaluate_retrieval.py
```

这些测试不加载 Embedding 模型、不访问网络，也不需要 FAISS 索引。完整评估则需要提前构建 `data/index/knowledge.faiss` 和 `data/index/knowledge.jsonl`。

---

# LangChain 版本实现

## 1. 功能与技术栈

| 模块 | LangChain API / 实现 |
|---|---|
| 模型接入 | `ChatOpenAI`（OpenAI-compatible endpoint） |
| Prompt | `ChatPromptTemplate` |
| Chain 组合 | LCEL：`prompt | model | StrOutputParser()` |
| 文本输出 | `StrOutputParser` |
| 结构化输出 | `PydanticOutputParser` + Pydantic v2 校验 + 一次修复 |
| 流式输出 | Runnable `.stream()` |
| 文档对象 | `langchain_core.documents.Document` |
| 文本切分 | `RecursiveCharacterTextSplitter`（沿用 Markdown 标题路径处理） |
| Embedding | 自定义 `ProjectEmbeddings(Embeddings)`，复用 BGE 和 query instruction |
| 向量库 | `langchain_community.vectorstores.FAISS` |
| 检索 | FAISS `similarity_search_with_score`，保留相似度阈值 |
| 工具 | `@tool` |
| Agent | LangChain 1.x `create_agent` |

### 2. 环境配置

要求 Python 3.14+ 和 uv。

```bash
git clone https://github.com/2530270770/Agent-learning.git
cd Agent-learning
git checkout feature/langchain-refactor
uv sync
```

在项目根目录创建 `.env`：

```dotenv
OPENAI_API_KEY=你的_API_Key
OPENAI_BASE_URL=https://api.llm.ustc.edu.cn/v1
LLM_MODEL=deepseek-flash
LLM_THINKING_ENABLED=false
APP_ENV=dev
LOG_LEVEL=INFO
```

配置由 `app/config.py` 的 Pydantic Settings 读取。不要提交真实 API Key。

### Provider 兼容性

`ChatOpenAI` 通过 OpenAI-compatible Chat Completions 接口连接服务。项目把 DeepSeek thinking 扩展参数放在 `extra_body` 中；该字段是否被服务端接受取决于供应商实现。如果请求报参数错误，可在 `app/langchain_version/llm.py` 暂时移除 `extra_body` 后验证基础调用。另外，LangChain 的 `ChatOpenAI` 主要按 OpenAI API 规范解析响应；第三方服务额外返回的 `reasoning_content`、`reasoning_details` 等非标准字段不保证被提取或保留。若业务依赖这些字段，应继续使用原生 SDK 或对应供应商的 LangChain 集成。不同供应商对工具调用、流式 chunk、usage 和结构化输出支持并不完全一致，必须以实际接口测试为准。原生 `app/llm.py` 保留了更细粒度的 SDK 响应访问和项目原有 metrics / retry 行为。

### 3. 文本任务

所有命令从仓库根目录运行。

### 摘要、分类、关键词和新闻抽取

```bash
uv run python -m scripts.assistant_langchain --task summary --file data/raw/sample.txt
uv run python -m scripts.assistant_langchain --task classify --text "物流很慢，我希望退款。"
uv run python -m scripts.assistant_langchain --task keywords --text "深度学习、大语言模型和 GPU 推动了生成式 AI 发展。"
uv run python -m scripts.assistant_langchain --task extract --text "2026年12月1日，某公司在上海发布新模型。"
```

结构化任务使用 `PydanticOutputParser` 生成格式约束，并由现有 Pydantic schema 校验。若解析失败，会把原始输出和解析错误交给模型修复一次；再次失败则抛出 `StructuredOutputError`。这里没有假设供应商一定支持 OpenAI 原生 JSON Schema 模式。

### 流式多轮对话

```bash
uv run python -m scripts.assistant_langchain --chat
```

底层通过 `ChatPromptTemplate | ChatOpenAI | StrOutputParser` 组合 Runnable，并调用 `.stream()` 逐块输出。

### 4. RAG 知识库

支持项目已有 TXT、Markdown、PDF、DOCX 加载器。Markdown 标题路径、PDF 页码等 metadata 继续沿用现有实现；切分结果被转换为 LangChain `Document`。

### 构建索引

把知识文档放入 `data/raw/knowledge/`，运行：

```bash
uv run python -m scripts.build_knowledge_base_langchain
```

索引保存到 `data/index/langchain_faiss/`，不会覆盖原生索引 `data/index/knowledge.faiss`。

### Embedding 适配器

`ProjectEmbeddings` 实现 LangChain 的 `Embeddings` 接口：
- `embed_documents(texts)` 调用 `EmbeddingModel.encode_documents`。
- `embed_query(text)` 调用 `EmbeddingModel.encode_query`，保留 BGE 查询指令。

因此不会因更换框架默认 Embedding 类而改变 query 前缀。

### FAISS 与相似度

向量由现有模型归一化，再使用 `DistanceStrategy.MAX_INNER_PRODUCT`。在当前归一化约定下，内积可作为 cosine-like 相似度使用。检索通过 `similarity_search_with_score` 获取分数，再应用 `min_score=0.40`。迁移前后仍应使用同一批 Query 比较 Top-K、分数和 Recall@K，不要把其他距离策略的阈值直接照搬过来。

注意：`FAISS.load_local(..., allow_dangerous_deserialization=True)` 仅适用于自己生成且可信的索引文件，不要加载来源不明的 pickle 文件。

### 5. Agent 与工具

先构建 LangChain 索引，再启动 Agent：

```bash
uv run python -m scripts.assistant_langchain --agent
```

Agent 模式通过 LangGraph 多模式流式事件同时观察模型输出和节点更新：`agent.stream(..., stream_mode=["messages", "updates"])`。模型文本 chunk 会立即输出；当模型发起工具调用时，CLI 显示工具名称和参数；工具节点完成后，CLI 显示工具返回结果预览，然后继续流式输出模型最终回答。工具调用和工具结果来自 Agent 本轮内部状态，不会被拼接进用户可见的最终回答。

Agent 使用 LangGraph SQLite Checkpointer（`SqliteSaver`）持久化状态，数据库默认位于 `data/checkpoints/agent.sqlite3`。CLI 为每个会话生成一个 `thread_id`，并通过 `config={"configurable": {"thread_id": thread_id}}` 将请求路由到对应会话。Checkpointer 保存完整的 LangGraph 消息状态，包括用户消息、模型的 Tool Call、工具返回的 ToolMessage 和最终回答；因此 CLI 每轮只需提交本轮新用户消息，不再自行维护 history 列表。 程序同时启用 `LANGGRAPH_STRICT_MSGPACK=true`，限制检查点反序列化允许的类型。SQLite 适合本地开发和轻量单机使用；多实例或生产部署应评估 PostgreSQL Checkpointer。

启动新会话：

```bash
uv run python -m scripts.assistant_langchain --agent
```

程序会打印当前 `thread_id`。退出后，使用相同 ID 可恢复之前的会话：

```bash
uv run python -m scripts.assistant_langchain --agent --thread-id <你的-thread-id>
```

不传 `--thread-id` 会创建一个新的独立会话。SQLite 数据库属于本地运行数据，不应提交到 Git。

工具：
- `get_weather(city)`：本地字典模拟天气，仅用于演示，不是真实天气服务。
- `retrieve_information(query)`：本地 FAISS Top-K 检索，按项目 Token 预算筛选并返回带来源上下文。

工具由 `@tool` 从函数签名和 docstring 生成 schema；`create_agent` 负责模型决策、工具执行和结果回传。工具不会因为装饰了 `@tool` 就自动执行。Agent 模式要求当前模型服务端支持 OpenAI 风格 Tool Calling。

### 6. 目录结构（新增部分）

```text
app/langchain_version/
├── __init__.py
├── llm.py          # ChatOpenAI 初始化
├── tasks.py        # Prompt、LCEL、PydanticOutputParser
├── knowledge.py    # Document、Embeddings、FAISS、Retriever
└── tools.py        # @tool 和 create_agent

scripts/
├── assistant_langchain.py
└── build_knowledge_base_langchain.py

tests/
└── test_langchain_tasks.py
```

原生实现仍在 `app/llm.py`、`app/tasks.py`、`app/knowledge/` 和 `app/tool/`，两套代码可以独立对照。

### 7. 测试与代码检查

```bash
uv run pytest -v
uv run pytest -v tests/test_langchain_tasks.py tests/test_agent_streaming.py
uv run ruff check app scripts tests
```

离线单元测试应 mock 模型调用。真实供应商兼容性（thinking 参数、工具调用、streaming、token usage）需要单独做集成测试。

### 8. LangChain API 与自定义代码的边界

| 原来自己实现 | LangChain 提供 | 仍需保留的业务逻辑 |
|---|---|---|
| 手写 messages 和 Prompt 拼接 | `ChatPromptTemplate` | Prompt 内容和业务规则 |
| 手动串接模型调用和解析 | LCEL Runnable | 业务级错误处理与修复策略 |
| 直接读取模型文本 | `StrOutputParser` / `PydanticOutputParser` | Pydantic schema 和业务校验 |
| 自己组织向量检索接口 | `Embeddings`、`FAISS`、Retriever API | BGE query instruction、阈值、Token 预算 |
| 自己生成工具 JSON Schema | `@tool` | 工具权限、参数语义、异常控制 |
| 自己编排 Tool Calling 循环 | `create_agent` | Agent system prompt、业务约束、效果评估 |

LangChain 提供统一接口、Runnable 组合和 Agent 编排，并不替代业务设计。项目保留了影响检索效果的 Markdown 章节 metadata、BGE 查询前缀、DeepSeek tokenizer Token 预算和来源格式化逻辑。

### 9. 与原生版本对比

使用同一份输入和知识库数据比较：
1. 任务输出是否符合相同 schema。
2. RAG Top-K、Recall@K、MRR 是否一致。
3. 首 Token 延迟、总耗时和 Token 用量。
4. 工具调用成功率、无关工具调用率和失败处理。
5. 代码复杂度、可测试性和供应商扩展参数控制力。

不要仅凭代码更短就判断 LangChain 版本效果更好；尤其要实测第三方 OpenAI-compatible API 的参数兼容性。
