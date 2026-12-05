# Agent-learning：LangChain 版智能助手与 RAG 项目

本分支在原有项目基础上增加 LangChain 1.x 实现，覆盖文本任务、结构化输出、流式调用、RAG 检索、FAISS 向量库和 Agent Tool Calling。原生 OpenAI SDK 实现仍保留在 `app/` 原位置，便于对照学习与回归；LangChain 版代码集中在 `app/langchain_version/`，不会覆盖原生实现。

> 当前分支：`feature/langchain-refactor`，从 `feature/llm-client-refactor` 创建。原分支保持不变。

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

## 2. 环境配置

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

`ChatOpenAI` 通过 OpenAI-compatible Chat Completions 接口连接服务。项目把 DeepSeek thinking 扩展参数放在 `extra_body` 中；该字段是否被服务端接受取决于供应商实现。如果请求报参数错误，可在 `app/langchain_version/llm.py` 暂时移除 `extra_body` 后验证基础调用。不同供应商对工具调用、流式 chunk、usage 和结构化输出支持并不完全一致，必须以实际接口测试为准。原生 `app/llm.py` 保留了更细粒度的 SDK 响应访问和项目原有 metrics / retry 行为。

## 3. 文本任务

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

## 4. RAG 知识库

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

## 5. Agent 与工具

先构建 LangChain 索引，再启动 Agent：

```bash
uv run python -m scripts.assistant_langchain --agent
```

工具：
- `get_weather(city)`：本地字典模拟天气，仅用于演示，不是真实天气服务。
- `retrieve_information(query)`：本地 FAISS Top-K 检索，按项目 Token 预算筛选并返回带来源上下文。

工具由 `@tool` 从函数签名和 docstring 生成 schema；`create_agent` 负责模型决策、工具执行和结果回传。工具不会因为装饰了 `@tool` 就自动执行。Agent 模式要求当前模型服务端支持 OpenAI 风格 Tool Calling。

## 6. 目录结构（新增部分）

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

## 7. 测试与代码检查

```bash
uv run pytest -v
uv run pytest -v tests/test_langchain_tasks.py
uv run ruff check app scripts tests
```

离线单元测试应 mock 模型调用。真实供应商兼容性（thinking 参数、工具调用、streaming、token usage）需要单独做集成测试。

## 8. LangChain API 与自定义代码的边界

| 原来自己实现 | LangChain 提供 | 仍需保留的业务逻辑 |
|---|---|---|
| 手写 messages 和 Prompt 拼接 | `ChatPromptTemplate` | Prompt 内容和业务规则 |
| 手动串接模型调用和解析 | LCEL Runnable | 业务级错误处理与修复策略 |
| 直接读取模型文本 | `StrOutputParser` / `PydanticOutputParser` | Pydantic schema 和业务校验 |
| 自己组织向量检索接口 | `Embeddings`、`FAISS`、Retriever API | BGE query instruction、阈值、Token 预算 |
| 自己生成工具 JSON Schema | `@tool` | 工具权限、参数语义、异常控制 |
| 自己编排 Tool Calling 循环 | `create_agent` | Agent system prompt、业务约束、效果评估 |

LangChain 提供统一接口、Runnable 组合和 Agent 编排，并不替代业务设计。项目保留了影响检索效果的 Markdown 章节 metadata、BGE 查询前缀、DeepSeek tokenizer Token 预算和来源格式化逻辑。

## 9. 与原生版本对比

使用同一份输入和知识库数据比较：
1. 任务输出是否符合相同 schema。
2. RAG Top-K、Recall@K、MRR 是否一致。
3. 首 Token 延迟、总耗时和 Token 用量。
4. 工具调用成功率、无关工具调用率和失败处理。
5. 代码复杂度、可测试性和供应商扩展参数控制力。

不要仅凭代码更短就判断 LangChain 版本效果更好；尤其要实测第三方 OpenAI-compatible API 的参数兼容性。
