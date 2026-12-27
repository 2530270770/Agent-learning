# 面向医疗健康知识库的 Agentic RAG 智能问答系统

> **kb-pa**：一个以 LangChain / LangGraph 为 Agent 编排层、以 Hierarchical Hybrid RAG 为检索核心的医疗健康问答项目。
> 技术栈：Python · LangChain / LangGraph · Milvus · PostgreSQL · FAISS · BM25 · RRF · Embedding · Cross-Encoder · Docker

## 项目简介

用户可以用自然语言描述症状或提出日常健康问题。系统由 Agent 理解意图，主动决定是否调用内部医疗知识库检索工具或外部工具，再结合检索证据生成通俗的健康科普回答，并在回答中标注来源、PDF 页码或 Markdown 章节。

项目重点不在“接一个聊天模型”，而在把 RAG 的每个关键环节做成可观测、可评估、可切换后端的工程实现：

- **Agentic 检索**：LangChain `create_agent` 将医疗知识库检索、网页搜索、天气查询封装为工具，由模型决定何时调用工具，并把工具结果回写给模型。
- **Hierarchical Hybrid RAG**：Dense + BM25 双路召回并发执行，RRF 融合候选，L3 Leaf 命中后按父子关系进行 L3 → L2 → L1 两阶段 Auto-merging。
- **Cross-Encoder 精排**：集成 `BAAI/bge-reranker-v2-m3`，采用候选池扩展 + 二阶段精排；保留精排前的 RRF 排名与分数用于对比和解释。
- **统一存储抽象**：`VectorStore` / `Retriever` 协议隔离上层业务与 FAISS、Milvus 的差异；Dense / 扁平索引的存储层支持 FAISS / Milvus 切换（BM25 依赖 Milvus），分层索引使用 PostgreSQL 保存 L1/L2、Milvus 保存 L3。
- **工程化能力**：稳定 Chunk 身份、结构化 Retrieval Trace、SQLite 会话持久化、离线评估脚本、单元测试、可选依赖与 Docker Compose。

> 本项目的语料用于健康教育和检索增强问答，不用于自动诊断、处方或替代医生判断。当前 `data/raw/knowledge/` 中的 12 篇中文健康教育文档来自 NIDCR、MedlinePlus、CDC、NHS 等公开健康教育资料，是项目作者人工整理的评估与教学语料，不是临床验证数据或医疗指南原文。

---

## 1. 整体架构

```mermaid
flowchart LR
    U[用户] --> CLI["scripts/assistant_langchain.py"]
    CLI --> A["LangGraph Agent<br/>create_agent"]
    A <-->|thread_id / 多轮状态| CP[(SQLite Checkpointer)]
    A -->|"工具调用"| T["RAGService"]
    A -->|web_search / get_weather| EXT[外部工具]
    T --> RR["RerankingRetriever<br/>Cross-Encoder"]
    RR --> H["HierarchicalHybridRetriever"]
    H --> H1["HybridRetriever<br/>RRF 融合"]
    H1 --> D["VectorStoreDenseRetriever"]
    H1 --> S["MilvusSparseRetriever<br/>BM25"]
    D --> MD[(Milvus<br/>L3 Dense)]
    S --> MS[(Milvus<br/>L3 Sparse)]
    H --> PG[(PostgreSQL<br/>L1 / L2 ParentStore)]
    A --> ANS["带引用的健康科普回答"]
```

离线建库：

```mermaid
flowchart LR
    SRC[data/raw/knowledge] --> L[loader<br/>TXT / MD / PDF / DOCX]
    L --> HS["HierarchicalSplitter<br/>BGE Token 计长"]
    HS --> L1["L1 文档根节点"]
    HS --> L2["L2 章节父节点"]
    HS --> L3["L3 检索叶子块"]
    L1 --> PG[(PostgreSQL ParentStore)]
    L2 --> PG
    L3 --> EMB["EmbeddingModel<br/>BAAI/bge-small-zh-v1.5"]
    EMB --> DENSE[(Milvus L3 Dense)]
    L3 --> BM25["Milvus BM25 Function<br/>中文 Analyzer"]
    BM25 --> SPARSE[(Milvus L3 Sparse)]
```

核心代码中，**Agent 默认检索入口**是 `get_reranked_hierarchical_retriever()`；`RAGService` 默认入口是扁平的 `get_reranked_hybrid_retriever()`，便于评估脚本和对照实验复用同一套契约。

---

## 2. Agent 工作流程

```text
用户输入
  -> create_assistant_agent(streaming=True, checkpointer=...)
  -> 模型判断意图
       ├─ 内部知识问题 -> retrieve_information -> RAGService -> HierarchicalHybridRetriever / Reranker
       ├─ 实时/外部信息 -> web_search
       └─ 天气问题     -> get_weather
  -> 工具结果以 ToolMessage 回写
  -> 模型结合证据生成回答
  -> 回答中标注 [资料N]，末尾列出来源
```

实现位置：

- `app/agent/factory.py`：`SYSTEM_PROMPT` 与 `create_assistant_agent()`；明确要求本地知识优先、外部搜索结果不可信、知识库事实必须标注引用。
- `app/agent/tools.py`：三个 LangChain `@tool`。`retrieve_information` 默认调用 `get_reranked_hierarchical_retriever()`，`top_k=5`、`min_score=0.40`、上下文 Token 上限 10000。
- `app/agent/llm.py`：统一构造 OpenAI 兼容的 `ChatOpenAI`，通过 `LLM_THINKING_ENABLED` 控制思考模式。
- `scripts/assistant_langchain.py`：交互式 CLI；使用 LangGraph `stream_mode=["messages", "updates"]` 同时输出模型文本、工具调用和工具结果。
- 会话持久化：SQLite Checkpointer 默认写入 `data/checkpoints/agent.sqlite3`，同一 `--thread-id` 可恢复多轮会话。
- 工具异常会被转换为普通文本结果返回，保证模型侧仍有对应的 `ToolMessage`，避免留下未闭合的 tool call；检测到历史中存在未闭合工具调用时，CLI 会自动切换到新的 `thread_id`。

---

## 3. Hierarchical Hybrid RAG 检索链路

### 3.1 一次 `retrieve_information` 的完整调用链

```text
retrieve_information(query)
  -> RAGService.retrieve_context(...)
  -> RerankingRetriever.retrieve(top_k=5)
       ├─ candidate_k = top_k * 3 = 15
       └─ HierarchicalHybridRetriever.retrieve(top_k=15)
            ├─ leaf_pool = top_k * 4 = 60
            ├─ HybridRetriever.retrieve(top_k=60, candidate_multiplier=2)
            │    ├─ Dense 分支：query embedding -> Milvus L3 Dense（候选 120）
            │    └─ BM25 分支：原始 query 文本 -> Milvus L3 Sparse（候选 120）
            │         两路通过 ThreadPoolExecutor 并发执行
            ├─ RRF 融合：score = Σ 1 / (rrf_k + rank)，rrf_k = 60
            ├─ 取融合候选 -> PostgreSQL ParentStore 读取父节点
            ├─ L3 -> L2 Auto-merging（按 sibling 命中比例）
            └─ L2 -> L1 Auto-merging（生成文档根级候选）
       ├─ Cross-Encoder 对最多 15 个候选打分
       ├─ 按 rerank_score 重排，取最终 5 条
       └─ 保留 base trace 到 stage_traces
  -> limit_context_by_tokens(max_tokens=10000)
  -> format_retrieved_context(...) 生成带来源编号的上下文
```

### 3.2 Dense 检索

- 模型：`BAAI/bge-small-zh-v1.5`，默认输出 512 维向量。
- 文档编码与 Query 编码都做 L2 归一化；向量相似度使用 Inner Product（IP），在归一化后与 Cosine Similarity 等价。
- Query 侧使用 BGE 检索指令前缀，缓存只保存 Query Embedding，不缓存检索结果或融合结果；缓存命中时返回副本，避免调用方修改缓存对象。
- `VectorStoreDenseRetriever` 负责 Query Embedding、分数阈值、候选映射和 `RetrievalTrace`，不直接把 FAISS / Milvus 的返回结构暴露给上层。
- 默认 `min_score=0.40` 只作用于 Dense 分支；BM25 分数尺度不同，不会套用 Dense 阈值。

### 3.3 BM25 Sparse 检索

- 不维护额外的 Python BM25 索引，而是在 Milvus Collection 中声明 `sparse_embedding` 字段，并通过 `FunctionType.BM25` + 中文 Analyzer 从 `content` 字段自动生成稀疏向量。
- 参数默认 `bm25_k1=1.2`、`bm25_b=0.75`；Sparse Collection 与 Dense Collection 分离。
- `MilvusSparseRetriever` 直接传原始 Query 文本，由 Milvus 完成分词、BM25 打分和检索。

### 3.4 RRF 融合

Dense 分数（IP）和 BM25 分数不在同一尺度，因此融合时只使用排名而不是原始分数：

$$
\text{score}_{\text{RRF}}(d) = \sum_{r \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_r(d)},\quad k=60
$$

- 两路先各自扩大候选池（默认 `candidate_multiplier=2`），再按 `chunk_id` 去重合并。
- 同一 Chunk 在不同分支的排名分别保留为 `dense_rank` / `sparse_rank`。
- 排序时使用确定性 tie-break（RRF 分数、Dense 排名、Sparse 排名、`chunk_id`），保证评估和测试可复现。
- 相关实现：`app/rag/hybrid.py`。

### 3.5 Cross-Encoder Reranker

- 模型：`BAAI/bge-reranker-v2-m3`；采用懒加载 + 线程锁，首次检索请求才加载模型。
- `RerankingRetriever` 先请求 `top_k * candidate_multiplier`（默认 3 倍）候选，再用 Cross-Encoder 对 `(query, chunk.content)` 成对打分，最后取 `top_k`。
- 精排后的 `RetrievalCandidate` 保留 `retrieval_rank`（精排前排名）、`rrf_score` 与新的 `rerank_score`，便于对比精排前后变化。
- 精排不会补回候选池中没有召回的文档；Recall@K 的上限仍由召回阶段决定。相关实现：`app/rag/reranker.py`。

---

## 4. L1 / L2 / L3 数据组织与 Auto-merging

| 层级 | 含义 | 存储 | 关键字段 |
|---|---|---|---|
| L1 | 文档根节点 | PostgreSQL `parent_chunks` | `root_chunk_id = chunk_id`，`parent_count` |
| L2 | 章节 / 父级上下文窗口 | PostgreSQL `parent_chunks` | `parent_chunk_id = L1`，`leaf_count`，`section_path` |
| L3 | 检索叶子块 | Milvus Dense + Sparse Collection | `parent_chunk_id = L2`，`root_chunk_id = L1` |

切分与稳定 ID：

- `HierarchicalSplitter` 以 BGE Tokenizer 计长：默认 L2 上限 2000 Tokens，L3 上限 450 Tokens，L3 重叠 64 Tokens。
- Markdown 文档先按标题路径切章，章节路径本身也计入 Token 预算；其他格式走通用递归切分。
- Document ID、Version ID、Chunk ID 都由来源、内容哈希、版本、切分器版本、层级、父子关系和页码等确定性生成。相同语料和参数重复建库会得到相同 ID，可以对确定性 ID 执行 upsert，而不是产生重复数据。
- 当前 Dense 模型 `BAAI/bge-small-zh-v1.5` 的最大输入长度为 512 Tokens；默认 450 Tokens 为章节路径前缀留出余量，避免 Dense 编码截断。如果后续增大 Chunk 或更换更长上下文模型，需要在检索评估中重新验证。

Auto-merging 规则（`app/rag/hierarchical.py`）：

1. **L3 → L2**：把命中的 L3 按 `parent_chunk_id` 分组，读取对应的 L2 父节点；若命中的唯一子块数量 ≥ `min_children_to_merge`（默认 2），且命中比例 `retrieved_children / leaf_count` ≥ `merge_threshold`（默认 0.5），则用父节点替换这些子节点。
2. **L2 → L1**：对上一步结果中仍为 L2 的候选重复相同逻辑，使用 `parent_count` 作为期望子节点数；L2→L1 使用更严格的 `root_merge_threshold`（默认 0.8），生成 L1 根级候选。
3. 合并后的候选继承被替换子节点的最小 `dense_rank` / `sparse_rank`，RRF 分数为子节点分数之和；检索 Trace 中记录每阶段合并数量与父节点明细。
4. 未达到阈值的 L3 / L2 候选保持原样，不会丢失细粒度命中。

设计目的：小 Chunk 有利于精确召回，父 Chunk 有利于补全上下文。Auto-merging 用可配置阈值在两者之间做动态切换。

---

## 5. 统一抽象与后端切换

`app/rag/` 按职责收敛为以下模块：

```text
contracts.py      数据契约：ChunkRecord / RetrievalCandidate / RetrievalTrace / RetrievalResult / VectorRecord
interfaces.py     Retriever / DenseRetriever / SparseVectorStore / Reranker 协议，阈值与 Trace 公共逻辑
vector_store.py   VectorStore 协议、FAISS / Milvus 实现、过滤条件编译、create_vector_store
retrievers.py     VectorStoreDenseRetriever 与 MilvusSparseRetriever 适配器
hybrid.py         Dense + BM25 并发召回与 RRF
hierarchical.py   HierarchicalHybridRetriever 与 L3→L2→L1 Auto-merging
hierarchical_indexing.py  分层建库：层级校验、Embedding、PostgreSQL / Milvus 写入
reranker.py       Cross-Encoder 与 RerankingRetriever
parent_store.py   ParentStore 协议、PostgreSQL 实现、create_parent_store
factory.py        组装检索器、缓存关闭入口、扁平建库入口
service.py        RAGService：检索结果转上下文
```

其中 `hierarchical.py` 与 `hierarchical_indexing.py` 分离：前者只负责在线检索与 Auto-merging，后者负责离线建库编排（层级校验、Embedding、PostgreSQL / Milvus 双存储写入和 Manifest）。

- `VectorStore` 统一提供 `reset / add / update / delete / search / close`，上层只依赖统一 `filters` 语义。
- Milvus 将过滤条件编译为原生标量 / JSON Filter 在数据库内执行；FAISS 没有原生元数据谓词，因此先在本地 payload 上过滤，再对符合条件的向量做精确检索。
- 扁平索引支持 `faiss` / `milvus` 切换；分层索引当前要求 `milvus` + PostgreSQL ParentStore，因为 L1/L2 与 L3 分别存储在不同系统中。
- 检索结果统一返回 `RetrievalResult`，包含候选列表、当前阶段 Trace，以及可选的历史阶段 `stage_traces`。Trace 默认不复制正文，便于评估和排查。

---

## 6. 离线评估与实验结果

### 6.1 数据与报告说明（重要）

- 当前医疗评估集是 `eval/datasets/rag_qa.jsonl`：12 篇健康教育文档，共 52 条 Query（36 条正样本、16 条负样本，8 条医疗近领域负样本 + 8 条领域外负样本）。详见 `eval/datasets/README.md`。
- 当前医疗语料上的 Reranker 对照实验见 `eval/reports/Reranker重排序实验报告.md`，原始结果在 `eval/reports/reranker_medical_hierarchical.*` 和 `eval/reports/reranker_medical_flat.*`。
- 当前医疗语料上的 Dense / Hybrid / Hierarchical 对照见 `eval/reports/Dense与HierarchicalHybrid对照实验报告.md`，原始结果在 `eval/reports/dense_vs_hierarchical_hybrid_medical.*`。
- 三组对照的汇总报告：`eval/reports/三组检索对照实验报告.md`。
- 其余历史报告提交于医疗语料切换之前，对应旧的 Kubernetes / Milvus / RAG 技术语料实验（`rag_qa_expanded.jsonl` 143 条或旧版 `rag_qa.jsonl` 52 条）。它们**不能**当作当前医疗语料的结果，也不能和当前医疗评估集直接横向比较。
- 因此 6.4–6.7 节引用的是**历史实验**，用于说明检索链路的工程方法与参数效果；当前医疗语料上的 Dense / Hybrid 对照见 6.3 节。

### 6.2 当前医疗语料：RRF vs RRF + Reranker

报告：`eval/reports/Reranker重排序实验报告.md`。当前 `rag_qa.jsonl`（52 条 Query，36 条可回答）、3 轮重复、`BAAI/bge-reranker-v2-m3`、`candidate_multiplier=3`；12 篇医疗文档已扩充至约 89,785 字符，L3 / 扁平分块保持 450 / 64 Tokens（位于 BGE-small 512 上限内），分层路径：

| K | RRF Recall | Reranked Recall | RRF MRR | Reranked MRR | RRF nDCG | Reranked nDCG |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19.44% | **52.78%** | 0.1944 | **0.5278** | 0.1944 | **0.5278** |
| 3 | 33.33% | **77.78%** | 0.2546 | **0.6343** | 0.2748 | **0.6710** |
| 5 | 50.00% | **83.33%** | 0.2949 | **0.6468** | 0.3454 | **0.6937** |

- 分层路径上 Reranker 改善 Top-1、Recall@3、Recall@5、MRR 和 nDCG；但扁平路径没有提升。
- 延迟 P50 从 65.58ms 增加到 1345.54ms，P95 从 84.83ms 增加到 1528.85ms（包含检索与精排，不含 LLM）。
- 扁平路径：Recall@1 52.78% → 50.00%，Recall@3 80.56% → 77.78%，Recall@5 88.89% → 88.89%，MRR@5 0.6722 → 0.6481。
- 目标数字 `65.3% → 92.1%` 在当前语料与配置下仍未复现；当前分层路径 Recall@5 为 50.00% → 83.33%。
- 实验前修正了 12 条缺少中间 Markdown 标题层级的评估标签；完整说明、指标口径和复现命令见实验报告。

### 6.3 当前医疗语料：Dense vs Hybrid / Hierarchical Hybrid

报告：`eval/reports/Dense与HierarchicalHybrid对照实验报告.md`。当前 `rag_qa.jsonl`（52 条 Query，36 条可回答）、Top-K=1/3/5、3 轮重复、关闭 Reranker、`min_score=None`；同 L3 叶块与同扁平 Chunk 下分别对照 Dense-only 与 Hybrid：

| 检索方案 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | P50 ms |
|---|---:|---:|---:|---:|---:|---:|
| Flat Dense | 38.89% | 77.78% | 86.11% | 0.5856 | 0.6556 | 5.49 |
| Flat Hybrid | **52.78%** | 75.00% | 86.11% | **0.6560** | **0.7073** | 10.03 |
| Hierarchical Dense | 41.67% | **80.56%** | **86.11%** | 0.6144 | 0.6775 | 5.77 |
| Hierarchical Hybrid | 25.00% | 47.22% | 72.22% | 0.4102 | 0.4869 | 32.42 |

- 同 L3 叶块下，Hierarchical Hybrid 相对 Dense-only 明显下降：Recall@5 86.11% → 72.22%，Recall@3 80.56% → 47.22%，MRR@5 0.6144 → 0.4102。450 配置下 Auto-merging 在 47/52 条 Query 上触发，替代 324 个 L3 Leaf，父块粒度与章节级标签不匹配是主要原因。
- 扁平路径 Hybrid 改善了 Top-1、MRR、nDCG：Recall@1 38.89% → 52.78%，MRR@5 0.5856 → 0.6560；但 Recall@5 保持 86.11%。
- Hierarchical Hybrid 相比 Flat Hybrid Recall@5 更低（72.22% vs 86.11%），P50 延迟更高（32.42ms vs 10.03ms），平均上下文 Tokens 更高（2679.8 vs 1392.3）。
- 本对照按最终 Top-K=5 直接检索；6.2 节 Reranker 报告中的 RRF 基线使用 15 条候选池再截断到 Top-5，两者不能直接混用。

### 6.4 历史实验：Dense / BM25 / Hybrid（旧 52 条技术语料）

报告：`eval/reports/hybrid_retrieval_comparison.md`。相同知识库、Top-K=1/3/5、Hybrid candidate multiplier=2、RRF k=60：

| 检索模式 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | P50 延迟 (ms) |
|---|---:|---:|---:|---:|---:|
| Dense | 85.94% | 100.00% | 100.00% | 0.9375 | 4.21 |
| BM25 Sparse | 79.69% | 100.00% | 100.00% | 0.9062 | 4.66 |
| Hybrid RRF | **89.06%** | 100.00% | 100.00% | **0.9531** | 7.12 |

结论：两路召回的差异主要体现在 Top-1 排序；RRF 不直接相加两路原始分数，而是利用排名互补性改善排序，同时保留各分支的独立 Trace。

### 6.5 历史实验：RRF vs RRF + Cross-Encoder（分层检索路径）

报告：`eval/reports/reranker_comparison.md`。`rag_qa_expanded.jsonl`（143 条，质量指标在 95 条可回答 Query 上宏平均）、3 轮重复、`BAAI/bge-reranker-v2-m3`、candidate multiplier=3，检索路径为 Hierarchical：

| K | RRF Recall | Reranked Recall | RRF MRR | Reranked MRR | RRF nDCG | Reranked nDCG | RRF Precision | Reranked Precision |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50.00% | **73.16%** | 0.5053 | **0.7368** | 0.5053 | **0.7368** | 0.5053 | **0.7368** |
| 3 | 83.16% | **91.58%** | 0.6456 | **0.8228** | 0.6932 | **0.8470** | 0.2807 | 0.3088 |
| 5 | 95.79% | 95.79% | 0.6751 | **0.8328** | 0.7458 | **0.8647** | 0.1937 | 0.1937 |

- 延迟（包含 Dense、BM25、RRF 和 Cross-Encoder，不含 LLM 生成；数据集 Query 已预热）：P50 `82.89 ms → 760.19 ms`，P95 `112.97 ms → 1924.51 ms`。
- 精排的收益主要是**更好的排序**：Recall@5 不变，MRR@5 提升 0.1577，nDCG@5 提升 0.1189，Precision@1 提升 0.2316；代价是明显的 Cross-Encoder 延迟。
- 该实验说明“候选池扩展 + 精排”能有效改善 Top-1 / 排序质量，但如果目标文档没有被召回，Reranker 无法补救。

### 6.6 历史实验：候选池与 Query Embedding Cache

报告：`eval/reports/hybrid_candidate_benchmark.md`、`eval/reports/query_embedding_cache_benchmark.md`。

- 候选池 multiplier=1/2/3 的对比中，multiplier=2 在 Recall@5、MRR 和延迟之间取得较稳妥的平衡；项目默认保留 `candidate_multiplier=2`，Reranker 阶段再扩大候选池。
- Query Embedding Cache（143 条不重复 Query，容量 512）在重复 Query 场景下，Hybrid 检索 P50 从 `29.28 ms` 降到 `7.24 ms`；冷启动场景基本无损。缓存只保存 Query 向量，不缓存检索结果，避免改变检索语义。

### 6.7 历史实验：Flat Hybrid vs Hierarchical Hybrid

报告：`eval/reports/flat_hierarchical_comparison.md`。同一技术语料、相同 Dense/BM25/RRF 配置下的对照：

| 检索方式 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | P50 延迟 (ms) | 平均上下文 Token |
|---|---:|---:|---:|---:|---:|---:|
| Flat Hybrid | 77.37% | 94.74% | 96.84% | 0.8579 | 12.22 | 567.4 |
| Hierarchical Hybrid | 65.79% | 91.58% | 94.74% | 0.7798 | 34.41 | 684.8 |

- Auto-merging 在该数据集上触发于 17/143 条 Query（11.89%），涉及 19 个父节点、39 个叶子块被替换。
- 这个对照说明层级检索不是“无条件更强”：它增加了 ParentStore 访问和合并开销，也会改变候选粒度；项目保留 Flat 与 Hierarchical 两条路径，正是为了在召回、上下文完整性和延迟之间做可验证的取舍，而不是把层级结构当作默认正确。
- 相关分析见 `learningnote/Flat Hybrid vs Hierarchical Hybrid 对照实验.md` 和 `进阶流程.md`。

### 6.8 指标口径

- **Precision@K / Recall@K**：按标注的 source / page / section 判定相关性；Precision 使用固定 K 作为分母。
- **MRR**：第一个相关结果排名倒数的平均值。
- **nDCG@K**：考虑相关结果位置和等级的归一化折损累计增益。
- **延迟**：仅统计检索链路，不包含 LLM 生成、网络请求和上下文 Token 统计；不同报告的温度设置、预热方式和数据规模不同，不能跨报告直接比较。
- **负样本**：正样本用于统计质量指标；负样本用于拒答 / 误召回分析，不应与正样本召回率混为一谈。

---

## 7. 环境配置与快速启动

### 7.1 环境要求

- Python 3.14+
- [uv](https://docs.astral.sh/uv/)
- Docker（可选：本地 PostgreSQL / Milvus；使用 FAISS 时可不启动 Milvus）
- 足够的磁盘与内存（Embedding 与 Cross-Encoder 模型会在首次使用时加载）

```bash
uv sync
```

需要 Milvus 或 PostgreSQL 时安装可选依赖：

```bash
uv sync --extra milvus --extra postgres
```

### 7.2 配置 `.env`

复制 `.env.example` 为 `.env`，至少配置模型与 Tavily Key：

```dotenv
OPENAI_API_KEY=你的_API_Key
OPENAI_BASE_URL=https://your-endpoint/v1
LLM_MODEL=your-chat-model
TAVILY_API_KEY=你的_Tavily_API_Key
APP_ENV=dev
LOG_LEVEL=INFO

VECTOR_STORE_BACKEND=faiss
FAISS_INDEX_DIR=data/index/langchain_faiss
EMBEDDING_DIMENSION=512

MILVUS_URI=http://localhost:19530
MILVUS_COLLECTION_NAME=knowledge_chunks
MILVUS_SPARSE_COLLECTION_NAME=knowledge_chunks_sparse
MILVUS_HIERARCHICAL_COLLECTION_NAME=knowledge_chunks_hierarchical
MILVUS_HIERARCHICAL_SPARSE_COLLECTION_NAME=knowledge_chunks_hierarchical_sparse
MILVUS_METRIC_TYPE=IP
MILVUS_INDEX_TYPE=FLAT

RERANKER_ENABLED=true
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RERANKER_CANDIDATE_MULTIPLIER=3

POSTGRES_DSN=postgresql://kb_pa:kb_pa_dev_password@localhost:5432/kb_pa
```

不要提交真实 API Key、`.env` 或本地索引数据。

### 7.3 启动依赖服务（可选）

```bash
# Milvus Standalone
docker compose -f docker-compose.milvus.yml up -d

# PostgreSQL（分层 ParentStore 需要）
docker compose -f docker-compose.postgres.yml up -d
```

Milvus 连通性 smoke test 使用独立 Collection，不会清空正式知识库：

```bash
uv run python -m scripts.milvus_smoke --mode write
uv run python -m scripts.milvus_smoke --mode verify
```

### 7.4 构建知识库

把知识文档放入 `data/raw/knowledge/`（当前仓库含 12 篇中文健康教育文档）。

**扁平索引（FAISS / Milvus 可切换）**

```bash
# FAISS
uv run python -m scripts.build_knowledge_base --backend faiss

# Milvus Dense
uv run python -m scripts.build_knowledge_base --backend milvus

# Milvus BM25 Sparse（供扁平 Hybrid 使用，另起一个 Collection）
uv run python -m scripts.build_knowledge_base --backend milvus --bm25
```

**分层索引（L1/L2 → PostgreSQL，L3 → Milvus Dense + BM25）**

```bash
uv run python -m scripts.build_hierarchical_knowledge_base --backend milvus --bm25
```

分层建库会先写父节点，再逐批写入 L3 向量；使用确定性 Chunk ID + upsert，更新元数据后重新运行即可补齐。Agent 的 `retrieve_information` 默认走分层路径，因此要使用默认 Agent 检索，需要先完成分层建库并配置 PostgreSQL / Milvus；只做扁平基线或评估时，可以不启动 PostgreSQL。

需要注意：FAISS 只是本地 Dense 存储，项目中的 BM25、Flat Hybrid 和 Hierarchical 检索都依赖 Milvus。`RAGService()` 默认的 Flat Hybrid 需要同时构建 Milvus Dense 与 Sparse 两个 Collection；纯 FAISS Dense 实验可以通过 `VectorStoreDenseRetriever` 显式注入。

### 7.5 启动 Agent

```bash
uv run python -m scripts.assistant_langchain
```

恢复多轮会话：

```bash
uv run python -m scripts.assistant_langchain --thread-id <thread-id>
```

### 7.6 运行离线评估

```bash
# Dense 基线
uv run python -m scripts.evaluate_retrieval --dataset eval/datasets/rag_qa.jsonl --top-k 1 3 5

# Dense / Sparse / Hybrid 对照
uv run python -m scripts.evaluate_hybrid_retrieval --dataset eval/datasets/rag_qa.jsonl --top-k 1 3 5

# RRF vs RRF + Reranker（默认 hierarchical，可加 --retrieval-path flat）
uv run python -m scripts.evaluate_reranker --dataset eval/datasets/rag_qa.jsonl --top-k 1 3 5
```

其他实验脚本仍保留在 `scripts/`：

- `compare_faiss_milvus.py`：FAISS / Milvus Dense top-k 一致性
- `compare_flat_hierarchical_hybrid.py`：Flat vs Hierarchical Hybrid
- `compare_dense_hybrid_paths.py`：Dense vs Flat / Hierarchical Hybrid
- `benchmark_hybrid_candidates.py`：Hybrid 候选池倍数
- `benchmark_query_embedding_cache.py`：Query Embedding Cache
- `download_medical_knowledge.py` / `download_nidcr_patient_education.py`：语料下载辅助
- `inspect_dense_vectors.py`：向量与索引检查

### 7.7 测试与代码检查

```bash
uv run pytest -q
uv run ruff check app scripts eval tests
```

离线单元测试不依赖真实模型 API；Milvus / PostgreSQL 的真实服务集成测试默认跳过，需设置 `RUN_MILVUS_INTEGRATION=1` / `RUN_POSTGRES_INTEGRATION=1` 后运行。

当前基线：`130 passed, 3 skipped`，`ruff check` 全部通过。

---

## 8. 项目结构与代码阅读路线

```text
kb-pa/
├── app/
│   ├── agent/
│   │   ├── factory.py          # Agent 构造与系统提示词
│   │   ├── llm.py              # ChatOpenAI 配置
│   │   └── tools.py            # retrieve_information / web_search / get_weather
│   ├── knowledge/
│   │   ├── loader.py           # TXT / Markdown / PDF / DOCX 流式加载
│   │   ├── splitter.py         # 扁平切分与 Markdown 标题感知
│   │   ├── hierarchical_splitter.py  # L1 / L2 / L3 切分
│   │   ├── chunk_models.py     # ChunkNode 数据契约
│   │   ├── embeddings.py       # BGE Token 统计、Query Cache、EmbeddingModel
│   │   ├── pipeline.py         # 扁平建库的稳定 ID
│   │   └── context.py          # 上下文格式化与 Token 预算
│   ├── rag/
│   │   ├── contracts.py        # 检索与向量数据契约
│   │   ├── interfaces.py       # Retriever / Reranker 协议与公共工具
│   │   ├── vector_store.py     # FAISS / Milvus VectorStore 与过滤条件
│   │   ├── retrievers.py       # Dense / BM25 Sparse 适配器
│   │   ├── hybrid.py           # 并发召回 + RRF
│   │   ├── hierarchical.py     # 分层检索 + Auto-merging
│   │   ├── hierarchical_indexing.py  # 分层建库与 Manifest
│   │   ├── reranker.py         # Cross-Encoder 与精排包装
│   │   ├── parent_store.py     # ParentStore 协议与 PostgreSQL 实现
│   │   ├── factory.py          # 检索器组装、缓存管理、扁平建库
│   │   └── service.py          # RAGService：检索结果 → Agent 上下文
│   ├── safe/get_json.py
│   └── config.py
├── eval/
│   ├── datasets/               # 医疗评估集与数据说明
│   ├── reports/                # 实验报告（当前医疗 + 历史技术语料）
│   └── retrieval/              # 指标与错误分析
├── scripts/                    # Agent、建库、评估、实验入口
├── tests/                      # 单元测试与可选集成测试
├── data/
│   ├── raw/knowledge/          # 知识库源文档
│   └── index/                  # FAISS / 索引 Manifest
├── learningnote/               # 设计与实验笔记
├── learning-note/              # 面试向流程说明
├── docker-compose.milvus.yml
├── docker-compose.postgres.yml
└── README.md
```

**建议的阅读顺序（面试时可按这条链讲）**

1. `scripts/assistant_langchain.py` → `app/agent/factory.py` → `app/agent/tools.py`：Agent 如何决定调用检索工具。
2. `app/rag/factory.py:get_reranked_hierarchical_retriever`：检索器如何组装。
3. `app/rag/reranker.py` → `app/rag/hierarchical.py` → `app/rag/hybrid.py` → `app/rag/retrievers.py`：精排、分层合并、RRF 与双路召回。
4. `app/rag/vector_store.py` 与 `app/rag/parent_store.py`：FAISS / Milvus / PostgreSQL 的存储边界与过滤语义。
5. `app/knowledge/hierarchical_splitter.py` → `app/rag/hierarchical_indexing.py`：离线三级切分与建库。
6. `app/rag/contracts.py` / `interfaces.py` / `service.py`：数据结构、协议与上下文组装。

> `learningnote/` 和 `learning-note/` 是开发过程中的设计与实验记录，其中的模块路径已按重构后的结构更新；文中的实验结论和阶段性表述仍保持当时的语境，当前代码以本 README 的目录结构为准。

---

## 9. 设计取舍与已知限制

- **RRF 不使用原始分数加权**：Dense IP 与 BM25 不可直接比较，排名融合更稳定；代价是无法利用分数的精细差异。
- **Reranker 有明确延迟成本**：Cross-Encoder 精排显著提升排序质量，但 CPU 上延迟明显；项目提供 `RERANKER_ENABLED` 和候选倍数配置，便于按场景权衡。
- **层级检索不是默认最优**：当前医疗语料 450 配置下，Hierarchical Hybrid 的 Recall@5 反而低于 Hierarchical Dense 与 Flat Hybrid，延迟也更高；Auto-merging 触发过多、父块粒度与章节级标签不匹配是直接原因。分层检索的价值需要在具体语料和合并策略上调优后再判断。
- **医疗数据规模小**：当前评估集是项目作者构造的诊断数据，不能支持临床安全、诊断准确性或真实用户体验结论；急症信号等场景应引导用户及时就医。
- **历史报告不能与当前医疗语料混用**：6.4–6.7 节是历史技术语料实验，当前医疗语料结果见 6.2–6.3 节实验报告。
- **分层索引依赖 Milvus + PostgreSQL**：FAISS 适合本地 Dense-only 索引与快速实验；BM25、Flat Hybrid 与分层检索需要 Milvus，分层建库 / 检索还需要 PostgreSQL。
- **Agent 与 RAG 的默认路径不同**：Agent `retrieve_information` 默认走 reranked hierarchical；`RAGService()` 默认走 reranked flat hybrid，便于基线与评估复用。
- **生产化尚未包含**：项目未实现鉴权、限流、多租户部署、可观测性平台接入和医疗合规审查；这些属于后续工程边界。

---

## 10. 参考文档

- [医疗健康评估集说明](eval/datasets/README.md)
- [Reranker 重排序实验报告](eval/reports/Reranker重排序实验报告.md)
- [Dense 与 Hierarchical Hybrid 对照实验报告](eval/reports/Dense与HierarchicalHybrid对照实验报告.md)
- [三组检索对照实验报告](eval/reports/三组检索对照实验报告.md)
- [知识库语料说明](data/raw/knowledge/README.md)
- [三级 Chunk 数据契约与 HierarchicalSplitter](learningnote/三级Chunk数据契约与HierarchicalSplitter.md)
- [Hierarchical Indexing Pipeline](learningnote/Hierarchical%20Indexing%20Pipeline.md)
- [Hierarchical Retriever 与 Auto-merging](learningnote/Hierarchical%20Retriever%20与%20Auto-merging.md)
- [PostgreSQL Parent Store](learningnote/PostgreSQL%20Parent%20Store.md)
- [Reranker 原理与实现](learningnote/Reranker原理与实现.md)
- [Reranker 评估实验报告](learningnote/Reranker评估实验报告.md)
- [Flat Hybrid vs Hierarchical Hybrid 对照实验](learningnote/Flat%20Hybrid%20vs%20Hierarchical%20Hybrid%20对照实验.md)
- [RAG 总体流程与面试指南](learning-note/RAG总体流程与面试指南.md)
- [项目进阶流程](进阶流程.md)
