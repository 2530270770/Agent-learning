# RAG Knowledge Agent：总体流程、核心实现与面试指南

> 对应分支：refactor/langchain-clean-architecture  
> 本文以当前仓库代码为准，覆盖知识入库、Dense + BM25 Sparse 并发混合检索、RRF 排序、Agent 工具调用、可观测性与测试。  
> 重点是解释“数据如何流动、每层负责什么、为什么这样设计”，而不是罗列概念。

## 1. 项目整体定位

这是一个面向本地知识库的 RAG Agent。用户提出问题后，LangChain Agent 根据系统提示词决定是否调用知识库检索工具；检索层默认使用 Hybrid Retrieval，同时执行 Dense Semantic Search 和 Milvus BM25 Sparse Search，再用 Reciprocal Rank Fusion（RRF）合并两路排名；最终把命中的 Chunk 整理成有来源信息、受 Token 预算约束的上下文，交给 LLM 生成回答。

当前核心链路：

用户问题
  -> LangChain create_agent
  -> retrieve_information 工具
  -> RAGService
  -> HybridRetriever
       |-> DenseRetriever：查询向量化 -> VectorStore.search
       |                       -> FAISS 或 Milvus
       |-> SparseRetriever：原始文本 -> Milvus BM25 Function
       |
       -> RRF 融合 -> RetrievalResult + RetrievalTrace
  -> 上下文 Token 限制与格式化
  -> ToolMessage 返回 Agent
  -> LLM 根据资料生成带来源标记的回答

离线建库链路：

data/raw/knowledge
  -> Loader
  -> Markdown 章节解析 / RecursiveCharacterTextSplitter
  -> 稳定 document / version / chunk ID
  -> BGE Embedding（Dense 向量）
  -> VectorRecord
  -> VectorStore（FAISS 或 Milvus）
  -> Manifest

注意：当前 Hybrid 的 Dense 分支通过 VECTOR_STORE_BACKEND 选择 FAISS 或 Milvus；Sparse 分支使用 Milvus 原生 BM25，且使用独立的 Sparse Collection。因此，若启用默认 Hybrid 检索，Sparse 所依赖的 Milvus 服务必须可用。不能把“Dense 支持 FAISS”误解成“Hybrid 完全不依赖 Milvus”。

## 2. 代码目录与职责

| 路径 | 核心职责 |
|---|---|
| app/agent/factory.py | 创建 LangChain Agent，注册工具和 System Prompt |
| app/agent/tools.py | 定义 retrieve_information、web_search、get_weather |
| app/agent/llm.py | 创建聊天模型 |
| app/rag/service.py | RAG 应用服务；把结构化检索结果转换成 Agent 可用上下文 |
| app/rag/factory.py | 组装 Dense / Sparse / Hybrid / Hierarchical / Reranked Retriever 并缓存实例；提供扁平建库入口 |
| app/rag/interfaces.py | Retriever / DenseRetriever / Reranker 协议、阈值过滤与 RetrievalTrace 构造 |
| app/rag/retrievers.py | Dense 检索适配器与 MilvusSparseRetriever：Embedding、阈值过滤、BM25 检索 |
| app/rag/hybrid.py | 并发执行双路检索、RRF 融合、生成 Hybrid Trace |
| app/rag/hierarchical.py | HierarchicalHybridRetriever 与 L3→L2→L1 Auto-merging |
| app/rag/hierarchical_indexing.py | 分层建库：层级校验、Embedding L3、PostgreSQL / Milvus 写入与 Manifest |
| app/rag/reranker.py | Cross-Encoder Reranker 与 RerankingRetriever |
| app/rag/contracts.py | ChunkRecord、RetrievalCandidate、RetrievalResult、Trace、VectorRecord 等数据契约 |
| app/rag/vector_store.py | VectorStore 协议、FAISS / Milvus 存储实现与 create_vector_store |
| app/rag/parent_store.py | ParentStore 协议、PostgreSQL Adapter 与 create_parent_store |
| app/knowledge/loader.py | TXT、Markdown、PDF、DOCX 加载 |
| app/knowledge/splitter.py | Markdown 标题层级解析和递归切分 |
| app/knowledge/pipeline.py | 组合加载与切分，并生成稳定 ID |
| app/knowledge/embeddings.py | BGE Tokenizer 计长、Query Embedding Cache 与文本向量化 |
| app/knowledge/context.py | 检索上下文 Token 预算控制和格式化 |
| scripts/build_knowledge_base.py | 建库命令行入口 |
| scripts/assistant_langchain.py | Agent CLI、流式输出、SQLite 会话持久化 |

分层原则：

- Agent 层只负责理解问题、选择工具、组织回答，不直接操作 Milvus。
- RAG Service 层负责应用流程，不绑定具体数据库。
- Retriever 层负责“如何检索、如何排序、如何解释结果”。
- VectorStore 层负责“如何存取向量和 Payload”，不负责 Agent Prompt 或 RRF。
- Knowledge 层负责把原始文件变成有结构、有身份的 Chunk。
- Factory 是组合根（Composition Root），负责把接口和具体实现装配起来。

## 3. 离线知识库构建流程

### 3.1 加载文件

- 入口：scripts/build_knowledge_base.py
- 核心：app/rag/factory.py 的 build_knowledge_base()
- 加载：app/knowledge/loader.py

当前支持 TXT、Markdown、PDF、DOCX：

- TXT / Markdown：读取文本和 source 路径。
- PDF：按页读取，每页生成一个 Document，并记录 page。
- DOCX：提取段落文本。
- 目录加载：递归遍历支持的扩展名，并排序后加载。

为什么保留 source、page 等 metadata？

检索命中后，系统不仅要返回内容，还要能告诉用户内容来自哪个文件、PDF 哪一页或 Markdown 哪个章节。Metadata 是后续引用、过滤、去重和追踪的基础。

### 3.2 Markdown 章节感知切分

核心：app/knowledge/splitter.py

Markdown 不直接全文切分，而是先识别标题层级，构造类似“RAG > Retrieval > Hybrid Search”的 section_path，再对每个章节使用 RecursiveCharacterTextSplitter。

当前默认参数：

- chunk_size = 500
- chunk_overlap = 80
- 长度单位是字符，不是 Token。
- 分隔符优先级：空行、换行、中文句末标点、逗号、空格，最后才逐字符切分。
- 代码围栏内部的 # 不会被识别成 Markdown 标题。

这样做的原因：

1. 先按语义结构切章节，减少跨主题 Chunk。
2. 再按长度切分，控制检索粒度。
3. Overlap 保留相邻片段的上下文连续性，降低答案刚好落在切分边界时的信息损失。
4. section_path 让检索结果可以定位回原始文档结构。

注意：chunk_size 当前按字符计数，并非模型 Token 数；上下文拼接阶段才会进行 Token 预算控制。

### 3.3 稳定 ID 与文档版本

核心：app/knowledge/pipeline.py 的 load_and_split()

系统为每个 Chunk 生成：

- document_id：由相对文件路径生成，表示逻辑文档身份。
- document_version_id：由文件内容 SHA256 生成，表示文档版本。
- content_hash：当前 Chunk 文本的 SHA256。
- chunk_id：综合文档版本、切分器版本、chunk_index、page、section 和 content_hash 生成。
- chunker_version：记录切分策略和参数，例如 recursive-char-v1:500:80。

为什么不能只用自增 ID？

自增 ID 不能表达“这个 Chunk 属于哪个文档版本”，文件更新后也难以识别哪些 Chunk 已经失效。稳定 ID 可以支持幂等重建、版本追踪、更新与删除策略，也能让检索结果跨构建过程保持可识别性。

当前代码的 document_id 与文件相对路径绑定；document_version_id 与文件内容摘要绑定。切分参数变化会通过 chunker_version 影响 chunk_id。

### 3.4 Embedding

核心：app/knowledge/embeddings.py

模型：BAAI/bge-small-zh-v1.5，默认输出 512 维向量。

文档向量：

- encode_documents(texts)
- normalize_embeddings=True
- 输出 float32 NumPy 数组

查询向量：

- encode_query(query)
- 在查询前添加模型使用的检索指令
- 同样进行 L2 归一化

为什么归一化？

向量归一化使向量长度统一。在归一化向量上，Inner Product 与 Cosine Similarity 的排序关系一致，减少向量模长对相似度的干扰。实际使用的 metric_type 仍由 VectorStore 配置决定，不能把不同度量的原始分数直接混在一起。

### 3.5 写入 VectorStore

核心：app/rag/factory.py 的 build_knowledge_base()

主要步骤：

1. 调用 load_and_split() 得到带稳定 ID 的 LangChain Document。
2. 按 batch_size 分批调用 encode_documents()。
3. 每条记录构造成 VectorRecord：
   - id = chunk_id
   - embedding = Dense 向量
   - payload = metadata + content
4. 调用 create_vector_store() 创建 FAISS 或 Milvus 实例。
5. reset=True 时重置目标索引 / Collection，再分批 add。
6. 若存储实现提供 flush()，全部写入完成后执行一次 flush。
7. 写出 manifest，记录 backend、Collection、Embedding 模型、维度、切分参数、metric、Chunk 数量等。

一个重要的安全细节：代码先完成全部 Chunk 的 Embedding，再创建并 reset 目标存储。这样可以避免 Embedding 阶段失败时，提前清空当前可用索引。

Manifest 是构建配置和结果的记录，不是向量数据本身，也不等同于 Milvus Collection。

### 3.6 构建命令

只构建 Dense 索引（后端由参数或配置决定）：

    uv run python -m scripts.build_knowledge_base --backend milvus

构建独立的 Milvus BM25 Sparse Collection：

    uv run python -m scripts.build_knowledge_base --backend milvus --bm25

第二条命令中的 --bm25 会开启 Milvus BM25 Function 对应的建库配置，并使用 Sparse Collection 名称。它不是“把 Dense 向量变成 Sparse 向量”，而是让 Milvus 根据原始文本字段和 BM25 Function 生成 Sparse 表示及倒排检索能力。

当前 app/rag/factory.py 中 build_knowledge_base() 的 reset 默认是 True，因此重新运行建库命令会重置目标索引 / Collection 后重新写入。执行前应确认 backend、collection_name 和 --bm25 参数，避免重置错误的目标。

## 4. VectorStore 抽象与 FAISS / Milvus

### 4.1 为什么需要 VectorStore

如果业务代码直接调用 pymilvus 或 FAISS，RAG Service 就会知道数据库细节。以后切换后端时，业务层和测试都要跟着修改。

当前通过 app/rag/vector_store.py 定义统一的存储接口（VectorRecord 和 VectorSearchHit 定义在 app/rag/contracts.py），用于规范写入与查询结果；FAISS 和 Milvus 分别实现存储行为。

app/rag/vector_store.py 的 create_vector_store() 根据 backend 配置创建具体实现。

Dense Retriever 依赖 VectorStore，而不是直接依赖 Milvus SDK。这样可以替换存储后端，也方便使用 Fake VectorStore 编写单元测试。

### 4.2 FAISS 与 Milvus 的定位

FAISS：

- 本地向量索引库，适合单机实验、轻量部署和测试。
- 当前项目保留它作为 Dense 检索后端。
- FAISS 不提供当前项目所使用的 Milvus 原生 BM25 Function，因此不能承担这里的 Sparse BM25 分支。

Milvus：

- 独立向量数据库服务，支持 Collection、Schema、Scalar 字段、Dense Vector、Sparse Vector、索引和过滤。
- Dense 检索使用向量字段和配置的 metric/index。
- Sparse 检索使用 Milvus BM25 Function 与 Sparse Vector 字段。
- 项目通过 pymilvus Client 与 Milvus Standalone 通信。

当前 Hybrid 结构是 Dense 后端可配置 + Sparse 固定使用 Milvus。要运行完整 Hybrid，Milvus Sparse Collection 必须已经构建且服务可连接。

### 4.3 FLAT、IVF_FLAT、HNSW 配置在哪里

文件：app/rag/vector_store.py

它读取 app/config.py 中的配置：

- MILVUS_INDEX_TYPE
- IVF 的 nlist / nprobe
- HNSW 的 M / efConstruction / ef

FLAT 是精确搜索，适合小数据集和基准验证；IVF_FLAT 先聚类再搜索部分簇，使用 nprobe 控制搜索范围；HNSW 使用图结构进行近似近邻搜索，M 和 efConstruction 影响建图，ef 影响查询搜索范围。

索引类型与 metric_type 是两个不同维度：前者决定索引结构，后者决定向量距离 / 相似度计算方式。

### 4.4 Milvus Collection 与生命周期

当前项目通过 docker-compose.milvus.yml 启动 Milvus Standalone 及其依赖。应用通过 MILVUS_URI 连接 Milvus。

- Collection：组织 Schema、实体和索引的逻辑容器，类似关系数据库中的表，但不等同于 SQL Table。
- Primary Key：Milvus 实体主键；本项目将稳定 chunk_id 用作记录 ID。
- Payload：保存 content、source、page、section_path、document_id 等字段。
- Dense Vector：BGE 生成的稠密向量。
- Sparse Vector：BM25 Function 产生的稀疏表示。
- Flush：将已写入数据持久化 / 推进可查询状态的操作；项目在批量建库结束后调用。
- Index Build：为向量检索建立索引结构，不等于插入数据本身。
- Growing / Sealed：Milvus Segment 的写入与查询相关状态；写入中的 Segment 与封存后可建立索引的 Segment 处理方式不同。

Docker stop 只停止容器，容器和挂载卷仍在；docker compose down 会移除容器和网络，但命名卷通常仍保留，除非显式使用 -v。是否保留数据最终取决于 Compose 的 volume 挂载配置。

## 5. 在线检索：Dense + Sparse Hybrid

### 5.1 Agent 如何进入 RAG

入口：scripts/assistant_langchain.py

脚本创建 LangGraph SQLite Checkpointer，创建 Agent，然后循环读取用户输入。每次调用 agent.stream()，并监听 messages 和 updates 两种事件：

- messages：模型 token / 消息流。
- updates：节点状态更新，可用于打印工具调用参数和工具结果。

Agent 构造：app/agent/factory.py 的 create_assistant_agent()

它调用 LangChain create_agent()，传入聊天模型、工具列表、checkpointer 和 SYSTEM_PROMPT。

系统提示词要求：内部知识优先使用 retrieve_information；最新互联网信息使用 web_search；天气使用 get_weather；使用知识库资料时标注 [资料N] 并列出来源。

Agent 不直接访问数据库。它通过工具调用进入 RAG。

### 5.2 工具层与 Service 层

工具：app/agent/tools.py

retrieve_information(query) 内部创建 RAGService，并调用：

    RAGService().retrieve_context(
        query,
        top_k=5,
        min_score=0.40,
        max_tokens=10000
    )

Service：app/rag/service.py

RAGService 默认通过 get_hybrid_retriever() 获取 HybridRetriever。retrieve() 返回结构化 RetrievalResult；retrieve_context() 再将候选转换成兼容字典、执行 Token 预算裁剪和格式化。

为什么需要 Service？

Agent 工具不应该知道 DenseRetriever、Milvus Collection 或 RRF 的细节。Service 把底层检索实现封装起来，使工具接口稳定，也方便将来替换检索策略。

### 5.3 Factory 如何组装 Retriever

文件：app/rag/factory.py

- get_dense_retriever()：创建 EmbeddingModel，读取模型维度，通过 create_vector_store() 创建 Dense 存储，再封装成 VectorStoreDenseRetriever。
- get_sparse_retriever()：创建独立的 Milvus VectorStore，指定 Sparse Collection 和 enable_bm25=True，再封装成 MilvusSparseRetriever。查询时不加载 EmbeddingModel。
- get_hybrid_retriever()：把上述两路 Retriever 交给 HybridRetriever。

这些工厂函数使用 lru_cache(maxsize=1)，避免每次用户提问都重复初始化模型和数据库连接。关闭时由 close_hybrid_retriever() 释放两路资源并清理缓存。

为什么 Sparse Factory 不需要 EmbeddingModel？

Dense 查询需要把自然语言 Query 编码成稠密向量；Milvus BM25 查询使用原始文本，由 Milvus Analyzer 和 BM25 Function 处理，不需要调用 BGE 查询向量模型。Sparse Collection 的 Schema 仍可能包含 Dense Vector 字段，因此 Factory 需要正确的维度配置，但这不代表 Sparse 查询会执行 Embedding。

### 5.4 Dense 检索分支

实现：app/rag/retrievers.py 的 VectorStoreDenseRetriever.retrieve()

流程：

1. 校验 query、top_k、min_score。
2. 调用 EmbeddingModel.encode_query() 得到归一化查询向量。
3. 调用 VectorStore.search(query_vector, top_k, filters)。
4. 将 VectorSearchHit 的 payload 转成 ChunkRecord。
5. 按 score_direction 判断 min_score 是否通过。
6. 构造 RetrievalCandidate，记录 raw_score、score_metric、score_direction、dense_rank。
7. 构造 RetrievalTrace，记录候选数量、返回数量、耗时、过滤原因和参数。

这里的 rank 是 Dense 分支内部排名，不是最终 Hybrid 排名。

### 5.5 Sparse BM25 检索分支

实现：app/rag/retrievers.py 的 MilvusSparseRetriever.retrieve()

流程：

1. 校验 query 和 top_k。
2. 将原始 query 文本传给 store.search_sparse()。
3. Milvus 使用 Collection 中配置的 BM25 Function / Analyzer 执行 Sparse Search。
4. 将命中结果转为 ChunkRecord 和 RetrievalCandidate。
5. 记录 BM25 raw_score、sparse_rank 和 RetrievalTrace。

BM25 的分数方向是 higher_is_better。Dense 分支的 min_score 不应该直接套到 BM25 分数上，因为两种检索的分数尺度与含义不同。

### 5.6 两路并发执行：ThreadPoolExecutor

实现：app/rag/hybrid.py 的 HybridRetriever.retrieve()

先计算候选池大小：

    candidate_k = max(top_k, top_k * candidate_multiplier)

默认 candidate_multiplier=2，因此最终 top_k=5 时，两路各自最多取 10 个候选。

然后创建：

    ThreadPoolExecutor(max_workers=2)

通过 executor.submit() 分别提交 Dense 和 Sparse 检索任务，得到两个 Future，最后调用 result() 获取结果。

为什么这是真正并发，而不是串行？

两个任务在等待任意一个结果之前都已经 submit 到线程池。Dense 和 Sparse 的 I/O / 计算可以重叠执行；主线程只是在 result() 处等待结果。整体耗时通常接近两路耗时的较大值加上融合开销，而不是两路耗时简单相加。实际收益取决于模型推理、数据库网络和线程调度开销。

线程池适合这里的原因：两路检索相互独立，且包含模型计算 / 数据库 I/O；线程池避免手动管理线程生命周期，也能通过 Future 收集结果和传播异常。

注意：当前实现没有对单路失败做降级兜底。任意 Future.result() 抛异常，Hybrid 检索就会失败；这是显式失败，而不是自动退化成 Dense-only。

### 5.7 RRF 融合

为什么不直接把 Dense score 和 BM25 score 相加？

两路分数不可直接比较：Dense 可能是 IP / COSINE / L2，Sparse 是 BM25。即使都叫 score，数值范围、分布和方向也不一样。

RRF 不使用原始分数，而使用每路排名：

    RRF(d) = Σ 1 / (k + rank_i(d))

当前默认 rrf_k=60。

例如某个 Chunk：
- Dense 排名第 2
- Sparse 排名第 5

则：

    RRF = 1 / (60 + 2) + 1 / (60 + 5)

如果一个 Chunk 只出现在 Dense 结果中，就只累加 Dense 项；只出现在 Sparse 结果中同理；两路都命中则累加两项，因此往往更靠前。

代码实现：

1. 用 chunk_id 作为融合键，保证同一个 Chunk 只保留一份。
2. 分别保存 dense_rank 和 sparse_rank。
3. 遍历唯一候选，按 RRF 公式累加分数。
4. 按 RRF score 降序排序。
5. 同分时依次按 dense_rank、sparse_rank、chunk_id 稳定排序，保证测试和评估可复现。
6. 截取最终 top_k，构造 Hybrid RetrievalCandidate。

candidate.rank 是融合后的最终排名；candidate.dense_rank / sparse_rank 是两条分支各自排名；rrf_score 是融合分数。不要混淆这三个概念。

### 5.8 RetrievalTrace 可观测性

- 数据结构定义：app/rag/contracts.py
- 构造逻辑：app/rag/interfaces.py
- Hybrid 生成：app/rag/hybrid.py

RetrievalResult 包含：

- candidates：真正返回给上层的结构化候选。
- trace：这次检索的过程记录。

Trace 记录 query、retrieval_mode、candidate_count、returned_count、filtered_count、elapsed_ms、候选排名、是否接受、过滤原因和参数。

Hybrid Trace 还记录：
- candidate_k、candidate_multiplier、rrf_k
- Dense / Sparse 各自 trace_id
- 两路候选数量
- 去重后的唯一候选数量
- Dense 阈值、Sparse 阈值、filters

Trace 不保存完整 Chunk 文本，避免日志冗余和敏感内容扩散；候选内容由 RetrievalCandidate 承载。Trace 的价值是回答“为什么这个结果被召回 / 被过滤、两路各贡献了什么、检索耗时多少”。

## 6. 上下文组装与回答生成

核心：app/rag/service.py 和 app/knowledge/context.py

RAGService.retrieve_context()：

1. 调用 retrieve() 得到 RetrievalResult。
2. 调用 to_legacy_dicts() 做兼容投影，保留结构化字段并提供旧格式字段。
3. 调用 limit_context_by_tokens() 控制最大 Token 数。
4. 调用 format_retrieved_context() 生成带资料编号、来源和内容的文本。

为什么要限制 max_tokens？

检索 top_k 只是条数上限，不是上下文长度上限。Chunk 长度不同，top_k=5 也可能超过模型上下文窗口或增加推理成本。Token 预算可以防止过长上下文挤占 System Prompt、对话历史和模型回答空间。

Agent 收到 ToolMessage 后，结合 System Prompt 和检索资料生成回答。提示词要求对知识库事实使用 [资料N] 标记，并列出实际使用的来源。检索负责找证据，LLM 负责组织答案；不能把 LLM 生成的文字当成检索证据本身。

## 7. 配置与运行

### 7.1 关键配置

配置定义：app/config.py

- VECTOR_STORE_BACKEND：Dense 存储后端，faiss 或 milvus。
- EMBEDDING_DIMENSION：Dense Embedding 维度，当前 BGE-small-zh-v1.5 默认 512。
- MILVUS_URI：Milvus 连接地址。
- MILVUS_COLLECTION_NAME：Dense Collection 名称。
- MILVUS_SPARSE_COLLECTION_NAME：Sparse BM25 Collection 名称。
- MILVUS_METRIC_TYPE：Dense 距离 / 相似度度量。
- MILVUS_INDEX_TYPE：FLAT / IVF_FLAT / HNSW。
- IVF / HNSW 参数：控制索引构建和搜索精度、性能权衡。
- MILVUS_BM25_K1 / MILVUS_BM25_B：BM25 参数。

### 7.2 启动 Milvus

在项目根目录：

    docker compose -f docker-compose.milvus.yml up -d

查看服务：

    docker compose -f docker-compose.milvus.yml ps

停止但保留容器：

    docker compose -f docker-compose.milvus.yml stop

重新启动已有容器：

    docker compose -f docker-compose.milvus.yml start

移除容器和网络（通常保留命名卷）：

    docker compose -f docker-compose.milvus.yml down

不要随意使用 down -v；它会删除 Compose 管理的命名卷，可能造成 Milvus 数据丢失。

### 7.3 构建并启动 Agent

先确保 .env 中模型、API Key、Vector Store 和 Milvus 配置正确，且所需 Collection 已构建。

构建 Dense：

    uv run python -m scripts.build_knowledge_base --backend milvus

构建 BM25 Sparse：

    uv run python -m scripts.build_knowledge_base --backend milvus --bm25

启动 Agent：

    uv run python -m scripts.assistant_langchain

退出后再次恢复同一会话：

    uv run python -m scripts.assistant_langchain --thread-id <上次输出的 thread_id>

CLI 使用 SQLite Checkpointer，数据库路径为 data/checkpoints/agent.sqlite3。thread_id 用于区分和恢复会话状态。

### 7.4 工具调用日志怎么看

scripts/assistant_langchain.py 会从 LangGraph updates 中输出：

- [Tool Call]：Agent 选择了哪个工具。
- [Tool Args]：工具参数，例如 query。
- [Tool Use]：开始执行工具。
- [Tool Result]：工具返回内容预览。

如果看到 retrieve_information，说明 Agent 已经调用本地 RAG 工具。要确认实际走 Hybrid，可结合 RAGService 默认 get_hybrid_retriever()、Hybrid Trace 的 retrieval_mode=hybrid，以及两路 trace_id / candidate_count 判断；仅看到工具名并不能单独证明底层一定执行了两路检索。

## 8. 测试与评估思路

当前仓库包含 tests、scripts/evaluate_retrieval.py、scripts/compare_faiss_milvus.py 等测试与评估入口。

建议按层验证：

1. Loader / Splitter：不同格式能否加载，Markdown 章节和代码块边界是否正确。
2. Pipeline：稳定 ID、版本 ID、Chunk ID 是否符合预期。
3. VectorStore：Fake 实现验证接口契约；真实 Milvus Integration 验证 Collection、插入、查询、过滤和生命周期。
4. Dense Retriever：验证 Embedding、分数方向、min_score、filters、Trace。
5. Sparse Retriever：验证 BM25 命中、排名、分数方向和 Trace。
6. Hybrid Retriever：验证两个任务确实提交到线程池、去重、RRF 分数、同分稳定排序、最终 top_k。
7. RAGService：验证 Token 限制和上下文格式。
8. Agent：验证工具注册、工具调用、ToolMessage 和会话恢复。

检索评估常见指标：

- Recall@K：相关文档是否被召回，关注召回覆盖率。
- Precision@K：返回结果中相关文档占比，关注结果纯度。
- MRR：第一个相关结果排名的倒数，关注首个正确结果出现得有多靠前。
- Hit Rate@K：前 K 个结果中是否至少有一个相关结果。

Dense、Sparse、Hybrid 应在同一评测集、相同 top_k 和相同标注下比较。除了指标，还要关注延迟、候选数、空结果比例和不同查询类型的表现。Hybrid 不保证所有查询都提升，尤其要单独分析关键词、专有名词、语义描述和短查询。

## 9. 面试高频问题与回答要点

### Q1：请介绍一下你的 RAG 系统整体架构。

回答要点：

项目分离离线建库和在线问答。离线阶段对 TXT、Markdown、PDF、DOCX 加载，Markdown 先按标题组织章节，再递归切分；生成稳定文档 / 版本 / Chunk ID，使用 BGE 生成 Dense 向量并写入 VectorStore。在线阶段由 LangChain Agent 调用 retrieve_information 工具，RAGService 默认使用 HybridRetriever，并发执行 Dense 和 Milvus BM25 Sparse 检索，使用 RRF 融合排名，经过 Token 预算控制后把资料返回 Agent，由 LLM 生成带来源标记的答案。

### Q2：为什么要做 Hybrid Retrieval？Dense 和 BM25 各有什么优缺点？

Dense 关注语义相似度，能处理同义表达和自然语言描述，但对精确关键词、缩写、编号、专有名词可能不够敏感。BM25 关注词项匹配和词频 / 逆文档频率，对关键词、实体名称和精确术语更有优势，但对同义表达和语义改写不够鲁棒。Hybrid 结合两种互补信号，提高不同查询类型下的召回机会。

### Q3：为什么选择 RRF，而不是直接加两个分数？

Dense 的 IP / COSINE / L2 与 BM25 的原始分数尺度不同，不能直接相加。RRF 只依赖各自排名，不需要做复杂的分数归一化。一个文档在两路都排名靠前时会累积贡献，因此适合异构检索结果融合。

### Q4：RRF 公式是什么？k 有什么作用？

RRF(d) = Σ 1 / (k + rank_i(d))。k 是平滑常数，降低排名差异对分数的影响程度。k 越大，排名靠前与靠后的分数差距相对越小；k 越小，头部排名的影响越明显。当前实现默认 k=60。

### Q5：你的 Dense 和 Sparse 是怎么并发的？

HybridRetriever.retrieve() 中创建 ThreadPoolExecutor(max_workers=2)，分别 submit DenseRetriever.retrieve 和 MilvusSparseRetriever.retrieve，两个 Future 都提交后再调用 result()。两路执行互不依赖，因此可以重叠执行。需要注意，线程池并不保证所有场景都加速，收益取决于数据库 I/O、Embedding 计算和线程调度成本。

### Q6：为什么 Sparse 检索不需要 EmbeddingModel？

当前使用 Milvus 原生 BM25 Function。查询时传入原始文本，由 Milvus Analyzer 处理文本并基于 BM25 执行 Sparse Search；不需要 BGE 把 Query 编码成 Dense 向量。Dense 分支仍然需要 EmbeddingModel。

### Q7：BM25 是怎么计算的？

BM25 综合词项在文档中的词频 TF、词项在整个语料中的逆文档频率 IDF，以及文档长度归一化。k1 控制词频饱和程度，b 控制文档长度归一化强度。Milvus 通过 Analyzer 处理文本，并由 BM25 Function 将文本字段转换成 Sparse 表示供倒排检索。

### Q8：为什么要分 Retriever 和 VectorStore 两层？

Retriever 负责查询处理、Embedding、阈值、排名语义、候选契约和 Trace；VectorStore 负责具体后端的数据写入和搜索。前者是检索策略，后者是存储能力。分层后可以替换 FAISS / Milvus，而不让 RAGService 和 Agent 感知底层 SDK。

### Q9：为什么需要 ChunkRecord、RetrievalCandidate、RetrievalResult？

ChunkRecord 表达知识片段本身及其身份、来源和版本；RetrievalCandidate 表达该 Chunk 在某个检索阶段的排名和分数；RetrievalResult 把候选列表和 Trace 一起返回。将内容实体与检索过程分开，避免把数据库命中结果、融合排名和业务上下文混成一个字典。

### Q10：rank、dense_rank、sparse_rank 有什么区别？

dense_rank 是 Dense 分支内部名次；sparse_rank 是 Sparse 分支内部名次；rank 是当前结果阶段的名次。对 Hybrid 最终候选来说，rank 是 RRF 融合后的排名。它们不能互相替代。

### Q11：为什么不直接把 min_score 同时传给 Dense 和 Sparse？

两路分数含义和范围不同。当前 min_score 只用于 Dense 分支；Sparse 的阈值默认 None，避免用 Dense 阈值错误过滤 BM25 结果。Hybrid 融合后再按 RRF 排名取 top_k。

### Q12：candidate_k 为什么大于最终 top_k？

如果每路只取最终 top_k，融合前候选池太小，可能错过某一路独有但在另一条路中有价值的候选。扩大候选池可以给 RRF 更多可融合对象，再从唯一候选中选最终 top_k。候选池越大，召回机会越多，但检索和融合开销也会增加。

### Q13：如何避免同一个 Chunk 在两路结果中重复？

使用稳定 chunk_id 作为融合字典的 key。Dense 和 Sparse 命中同一个 chunk_id 时更新同一条 entry，分别记录两路 rank，最终只生成一个候选。

### Q14：为什么需要稳定 chunk_id？

稳定 ID 用于跨构建识别同一个 Chunk，支撑去重、版本管理、更新和删除。当前 ID 综合文档版本、切分器版本、Chunk 顺序、章节 / 页码和内容哈希，避免只依赖不稳定的数组下标。

### Q15：Chunk Size 和 Overlap 如何选择？

Chunk 太小可能缺少上下文，太大则主题混杂、检索粒度变粗且占用更多上下文。Overlap 用于缓解边界信息丢失，但过大增加重复内容、索引体积和检索冗余。应结合文档结构、查询类型和 Recall / Precision 评估调整。当前默认 500 字符、Overlap 80 字符，是项目配置，不是通用最优值。

### Q16：为什么 Markdown 要按标题切分？

标题通常表达主题边界。先保留标题路径，再在章节内递归切分，可以让 Chunk 具有更明确的语义范围，并在回答时定位来源章节。代码块内部的标题符号不能当作真正章节标题，因此解析器需要跟踪围栏状态。

### Q17：FAISS 和 Milvus 有什么区别？项目为什么保留两者？

FAISS 是本地向量索引库，适合单机和轻量实验；Milvus 是独立向量数据库服务，提供 Collection、索引、过滤、持久化和 Sparse / BM25 等能力。项目通过 VectorStore 抽象 Dense 存储后端，同时利用 Milvus 原生 BM25 实现 Sparse 分支。当前完整 Hybrid 依赖 Milvus Sparse Collection。

### Q18：FLAT、IVF_FLAT、HNSW 怎么选？

FLAT 精确扫描，结果精确但规模变大后成本高；IVF_FLAT 通过聚类缩小搜索范围，nprobe 控制搜索簇数量；HNSW 用图结构做近似近邻搜索，M、efConstruction 和 ef 分别影响图构建与查询搜索。实际选择要在召回率、延迟、内存和数据规模之间权衡。

### Q19：为什么要有 RetrievalTrace？

Trace 让检索可解释、可调试、可评估。它记录查询模式、耗时、候选数、返回数、过滤原因、参数，以及 Hybrid 两路的 Trace ID 和候选统计。出现错误结果时，可以分析是 Dense 没召回、Sparse 没召回、阈值过滤，还是融合排序导致。

### Q20：如何处理 Milvus 不可用？

当前 Hybrid 两路都需要成功返回，Future.result() 的异常会向上抛出，检索失败会传递到工具调用 / Agent 层；当前实现没有自动降级为 Dense-only。生产化可以增加超时、健康检查、熔断和可配置降级策略，并在 Trace / 日志中明确标注 degraded mode，不能静默吞掉错误。

### Q21：如何保证知识库更新后索引一致？

当前建库脚本默认 reset=True，适合当前阶段的全量重建；文件内容变化会生成新的 document_version_id 和 chunk_id。更进一步可实现增量更新：扫描文件摘要，比较版本，删除旧版本 Chunk，插入新版本 Chunk，并记录构建状态和失败恢复信息。不能只插入新 Chunk 而不清理旧版本，否则会检索到过期内容。

### Q22：如何评估 Hybrid 是否真的更好？

使用同一份带相关性标注的数据集，分别运行 Dense、Sparse、Hybrid，比较 Recall@K、Precision@K、MRR、Hit Rate@K，同时记录 P50 / P95 延迟、空结果率和不同查询类别表现。不能只凭单个问题的主观体验判断；也不能只看 Recall 而忽略 Precision 和延迟。

### Q23：Agent 和传统 RAG Chain 的区别是什么？

传统 RAG Chain 通常是固定流程：检索后生成。Agent 可以根据 System Prompt 和模型判断选择工具，例如知识库检索、互联网搜索或天气查询，也可以组合多个工具。当前项目中 Agent 决定是否调用 retrieve_information，真正的检索逻辑仍封装在 RAG Service 中。Agent 的自主决策不意味着检索过程本身由 Agent 实现。

### Q24：为什么需要 SQLite Checkpointer 和 thread_id？

Checkpointer 保存 LangGraph 状态，thread_id 标识一条会话线程。相同 thread_id 再次启动时可以恢复之前的会话状态；不同 thread_id 对应不同会话。它保存的是 Agent 会话状态，不是 Milvus 知识库，也不是 RetrievalTrace。

### Q25：当前系统有哪些局限和下一步优化？

当前实现的边界要如实说明：

1. Hybrid 任一路失败会使整次检索失败，尚未实现单路降级。
2. 建库以全量 reset 为主，尚需完善可靠的增量更新与版本回收。
3. 当前 Chunk 长度按字符计算，后续可评估 Token-aware splitter。
4. 还可增加 Reranker，对 RRF Top-N 做精排。
5. 可以按查询类型动态调整 Dense / Sparse 权重或候选池大小。
6. 需要持续用评测集验证检索质量、延迟和资源开销，而不是只追求更复杂的架构。

## 10. 面试时建议画出的两张图

### 离线建库

    Files
      -> Loader
      -> Markdown Section Parser
      -> Recursive Splitter
      -> Stable IDs + Metadata
      -> BGE Embedding
      -> VectorRecord
      -> VectorStore
      -> FAISS / Milvus Collection
      -> Manifest

### 在线问答

    User
      -> LangChain Agent
      -> retrieve_information
      -> RAGService
      -> HybridRetriever
          -> ThreadPoolExecutor
              -> Dense: BGE Query Embedding -> VectorStore Search
              -> Sparse: Raw Query -> Milvus BM25 Search
          -> Deduplicate by chunk_id
          -> RRF Fusion
          -> RetrievalResult + Trace
      -> Token Budget + Context Formatting
      -> ToolMessage
      -> LLM Answer + Source Citations

## 11. 面试表达时最重要的边界

- 不要说 BM25 查询也调用了 BGE；当前 Sparse 查询直接使用原始文本。
- 不要说 RRF 对 Dense score 和 BM25 score 做加权求和；它融合的是排名。
- 不要说 rank、dense_rank、sparse_rank 是同一个东西。
- 不要说 Agent 直接访问 Milvus；工具调用经过 RAGService 和 Retriever。
- 不要说 FAISS 可以执行当前项目的 Milvus 原生 BM25 Function。
- 不要说 Hybrid 在 Milvus 不可用时会自动退化；当前代码是异常向上传播。
- 不要把 Manifest 当作向量索引，也不要把 Flush 当作 Index Build。
- 不要把 top_k 当作 Token 数；上下文还有独立的 Token 预算。
- 面试中区分“当前已经实现”和“后续可优化”，避免把规划说成已有能力。

---
这份笔记是当前项目 RAG 主流程的统一入口。若代码后续发生变化，应优先更新本文件中的文件路径、参数默认值、降级行为和运行命令。
