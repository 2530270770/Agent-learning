# Flat Hybrid vs Hierarchical Hybrid 对照实验

- 实验时间（UTC）：2026-12-27T12:25:39.632093+00:00
- Git commit：441e312a29111e20e9a6cc1f0057e61e320f291e
- Dataset：`eval/datasets/rag_qa.jsonl`
- Dataset SHA256：`da53d9b2c80c8c6b5294c3283f31bc73614c7867da6667e0fed50d8579547c59`
- Query：52（正样本 36 / 负样本 16）
- Corpus SHA256：`c8d286b7ff3e0ebf79c2f4c3604c5fd8133813447e05a440578bed4a57cba8a9`
- Top-K：[1, 3, 5]；重复轮数：3

## 核心指标

| 检索方案 | K | Precision@K | Precision@Returned | Recall@K | MRR |
|---|---:|---:|---:|---:|---:|
| flat_hybrid | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| flat_hybrid | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| flat_hybrid | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| hierarchical_hybrid | 1 | 0.6111 | 0.6111 | 0.6111 | 0.6111 |
| hierarchical_hybrid | 3 | 0.2963 | 0.3935 | 0.8889 | 0.7454 |
| hierarchical_hybrid | 5 | 0.1889 | 0.2486 | 0.9444 | 0.7579 |

## 父节点包含答案的结构覆盖指标

该指标与章节精确命中分开统计：L3 要求章节精确匹配；L2 章节路径是标注章节的祖先时算覆盖；L1 同源文档根节点视为覆盖该文档中的标注章节。L1/L2 是结构包含代理指标，不代表对答案文本做了语义验证。

| 检索方案 | K | Precision@K | Precision@Returned | Parent Context Recall@K | MRR |
|---|---:|---:|---:|---:|---:|
| flat_hybrid | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| flat_hybrid | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| flat_hybrid | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| hierarchical_hybrid | 1 | 0.6111 | 0.6111 | 0.6111 | 0.6111 |
| hierarchical_hybrid | 3 | 0.2963 | 0.3935 | 0.8889 | 0.7454 |
| hierarchical_hybrid | 5 | 0.1889 | 0.2486 | 0.9444 | 0.7579 |

## 延迟与上下文成本

| 检索方案 | P50 (ms) | P95 (ms) | 平均上下文 Token | P95 Token |
|---|---:|---:|---:|---:|
| flat_hybrid | 15.86 | 33.78 | 697.7 | 822.1 |
| hierarchical_hybrid | 78.94 | 235.61 | 1614.8 | 2500.9 |

## Auto-merging 统计

| 指标 | Hierarchical Hybrid |
|---|---:|
| 发生合并的 Query 数 | 6 |
| Query Merge Rate | 11.54% |
| 合并 Parent 总数 | 6 |
| 平均每 Query 合并 Parent 数 | 0.12 |
| 被 Parent 替代的 Leaf 数 | 13 |
| Leaf 压缩率 | 1.25% |

## 负样本拒答表现

| 检索方案 | False Positive Rate | Abstention Rate |
|---|---:|---:|
| flat_hybrid | 1.0000 | 0.0000 |
| hierarchical_hybrid | 1.0000 | 0.0000 |

## 实验设计与口径

- 两组读取同一份 JSONL 数据集；报告记录数据集 SHA256，确保 Query 与人工标注一致。
- 两组使用相同的 Milvus Dense / Sparse 后端、Embedding、RRF k、Hybrid candidate multiplier、Top-K 和 min_score=None。
- Flat Hybrid 直接返回 L3 Leaf；Hierarchical Hybrid 在同样的 Dense + BM25 + RRF 之后读取 PostgreSQL ParentStore，并按 leaf_count 覆盖率执行 L3→L2 Auto-merging。
- 质量指标只使用每个方案最后一轮结果；重复轮次用于延迟测量，不把重复 Query 当成额外标注样本。
- 延迟包含检索器调用（Embedding、Dense/Sparse 查询、RRF；分层方案还包含 ParentStore 读取和 Auto-merging），不包含 LLM 生成和上下文 Token 计数。
- 上下文 Token 使用项目现有 count_tokens 与 format_retrieved_context；同一 max_tokens 预算，按检索顺序加入候选。
- Precision / Recall / MRR 沿用 eval.retrieval.metrics，按 source/page/section 评估单元匹配。
- Query Merge Rate = 至少合并一个 Parent 的 Query 数 / 全部 Query 数。
- Leaf Compression Rate = 被 Parent 替代的 Leaf 数 / 分层检索实际召回的 Leaf 候选总数。该指标描述候选压缩，不等价于 Token 节省。
- 负样本 FPR 仅表示检索器是否返回任何候选，不代表 LLM 最终回答错误率。
- 两组共用相同的知识源文件，但使用各自预先构建的 Flat / Hierarchical Collection；实验不会自动重建索引。

## 配置与环境

```json
{
  "embedding_model": "BAAI/bge-small-zh-v1.5",
  "embedding_dimension": 512,
  "dense_backend": "milvus",
  "flat_dense_collection": "knowledge_chunks",
  "flat_sparse_collection": "knowledge_chunks_sparse",
  "hierarchical_dense_collection": "knowledge_chunks_hierarchical",
  "hierarchical_sparse_collection": "knowledge_chunks_hierarchical_sparse",
  "parent_store": "PostgreSQL",
  "metric": "IP",
  "rrf_k": 60,
  "hybrid_candidate_multiplier": 2,
  "hierarchical_leaf_candidate_multiplier": 4,
  "flat_rrf_output_pool_multiplier": 4,
  "matched_pre_final_candidate_budget": 20,
  "l3_to_l2_merge_threshold": 0.5,
  "l2_to_l1_merge_threshold": 0.8,
  "min_children_to_merge": 2,
  "top_k": [
    1,
    3,
    5
  ],
  "min_score": null,
  "context_budget": 10000,
  "repeats": 3,
  "warmup_per_retriever": 1
}
```

## Per-query 结果

### flat_hybrid

- `med-gum-001` answerable=True latency=14.95ms context=770 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 1. 为什么需要离线评估
- `med-gum-002` answerable=True latency=14.71ms context=635 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 实现要点与工程实践
- `med-gum-003` answerable=True latency=17.39ms context=714 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-multi-query.md :: Multi-Query Retrieval 多查询检索 > 实现要点与工程实践
- `med-tooth-001` answerable=True latency=23.75ms context=690 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\16-agent-memory.md :: Agent Memory 记忆设计 > 实现要点与工程实践
- `med-tooth-002` answerable=True latency=14.73ms context=697 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\22-query-decomposition.md :: Query Decomposition 查询分解 > 实现要点与工程实践
- `med-tooth-003` answerable=True latency=21.81ms context=633 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\05-parent-child.md :: Parent-Child Retrieval 父子分块检索 > 建议验证
- `med-head-001` answerable=True latency=26.71ms context=883 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\01-prompt-injection-and-tool-security.md :: Agent Prompt Injection 与 Tool 安全 > 2. RAG 中的间接 Prompt Injection
- `med-head-002` answerable=True latency=25.42ms context=696 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\06-probes.md :: Kubernetes Liveness、Readiness 与 Startup Probe > 核心概念
- `med-head-003` answerable=True latency=26.31ms context=757 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 3. 倒排索引
- `med-fever-001` answerable=True latency=17.93ms context=648 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\08-shards.md :: Milvus Shards 分片 > 建议验证
- `med-fever-002` answerable=True latency=20.11ms context=661 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\08-shards.md :: Milvus Shards 分片 > 建议验证
- `med-fever-003` answerable=True latency=17.14ms context=643 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\13-self-rag.md :: Self-RAG 自反思检索生成 > 建议验证
- `med-cough-001` answerable=True latency=17.28ms context=687 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\14-corrective-rag.md :: Corrective RAG 纠错式检索 > 核心概念
- `med-cough-002` answerable=True latency=20.72ms context=576 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\04-insert-upsert-delete.md :: Milvus Insert、Upsert 与 Delete > 实现要点与工程实践
- `med-cough-003` answerable=True latency=28.48ms context=780 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-contextual-retrieval.md :: Contextual Retrieval 上下文增强检索 > 实现要点与工程实践
- `med-throat-001` answerable=True latency=20.09ms context=711 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\06-sentence-window.md :: Sentence Window Retrieval 句子窗口检索 > 核心概念
- `med-throat-002` answerable=True latency=13.77ms context=717 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 参考资料
- `med-throat-003` answerable=True latency=16.61ms context=681 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\06-probes.md :: Kubernetes Liveness、Readiness 与 Startup Probe > 核心概念
- `med-stomach-001` answerable=True latency=18.77ms context=739 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 3. Chunk Size 与 Overlap 的权衡
- `med-stomach-002` answerable=True latency=15.39ms context=714 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-contextual-retrieval.md :: Contextual Retrieval 上下文增强检索 > 实现要点与工程实践
- `med-stomach-003` answerable=True latency=14.71ms context=612 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-contextual-retrieval.md :: Contextual Retrieval 上下文增强检索 > 实现要点与工程实践
- `med-diarrhea-001` answerable=True latency=15.53ms context=639 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\15-message-queue.md :: Message Queue 消息队列 > 实现要点与工程实践
- `med-diarrhea-002` answerable=True latency=16.03ms context=678 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\18-citation-grounding.md :: RAG 引用与证据溯源 > 建议验证
- `med-diarrhea-003` answerable=True latency=18.54ms context=755 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 1. 为什么需要索引
- `med-bp-001` answerable=True latency=14.32ms context=695 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\01-rag-overview.md :: Retrieval-Augmented Generation（RAG）概述 > 4. 如何判断 RAG 是否有效
- `med-bp-002` answerable=True latency=13.77ms context=642 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\14-budget-control.md :: Agent Budget 与终止条件 > 实现要点与工程实践
- `med-bp-003` answerable=True latency=16.66ms context=664 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\09-compaction.md :: Milvus Compaction 数据压缩整理 > 核心概念
- `med-diabetes-001` answerable=True latency=18.55ms context=642 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\12-agentic-rag.md :: Agentic RAG 智能体检索 > 建议验证
- `med-diabetes-002` answerable=True latency=24.96ms context=679 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\12-agentic-rag.md :: Agentic RAG 智能体检索 > 实现要点与工程实践
- `med-diabetes-003` answerable=True latency=14.39ms context=706 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\24-chunk-evaluation.md :: Chunking Evaluation 分块策略评估 > 建议验证
- `med-emergency-001` answerable=True latency=13.30ms context=722 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\15-adaptive-retrieval.md :: Adaptive Retrieval 自适应检索 > 核心概念
- `med-emergency-002` answerable=True latency=15.49ms context=734 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 实现要点与工程实践
- `med-emergency-003` answerable=True latency=15.39ms context=952 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\13-human-in-the-loop.md :: LangGraph Human-in-the-Loop > 核心概念
- `med-meds-001` answerable=True latency=14.60ms context=781 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\10-tool-retry.md :: Agent Tool Retry 与幂等性 > 核心概念
- `med-meds-002` answerable=True latency=14.78ms context=644 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\13-human-in-the-loop.md :: LangGraph Human-in-the-Loop > 核心概念
- `med-meds-003` answerable=True latency=13.87ms context=677 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\05-parent-child.md :: Parent-Child Retrieval 父子分块检索 > 实现要点与工程实践
- `med-neg-near-001` answerable=False latency=13.75ms context=700 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\15-range-search.md :: Milvus Range Search 范围检索 > 实现要点与工程实践
- `med-neg-near-002` answerable=False latency=15.05ms context=632 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\01-prompt-injection-and-tool-security.md :: Agent Prompt Injection 与 Tool 安全 > 3. Tool 安全原则 > 资源限制
- `med-neg-near-003` answerable=False latency=15.17ms context=754 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 4. Analyzer 的作用
- `med-neg-near-004` answerable=False latency=15.89ms context=637 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\12-observability.md :: Agent Observability 可观测性 > 实现要点与工程实践
- `med-neg-near-005` answerable=False latency=14.40ms context=699 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\14-corrective-rag.md :: Corrective RAG 纠错式检索 > 核心概念
- `med-neg-near-006` answerable=False latency=14.46ms context=639 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\06-text-splitters.md :: LangChain Text Splitters > 实现要点与工程实践
- `med-neg-near-007` answerable=False latency=15.93ms context=757 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\01-rag-overview.md :: Retrieval-Augmented Generation（RAG）概述 > 4. 如何判断 RAG 是否有效
- `med-neg-near-008` answerable=False latency=15.02ms context=633 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 核心概念
- `med-neg-out-001` answerable=False latency=15.42ms context=628 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `med-neg-out-002` answerable=False latency=14.15ms context=681 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\06-postgres-index.md :: PostgreSQL 索引与查询计划 > 核心概念
- `med-neg-out-003` answerable=False latency=14.62ms context=657 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `med-neg-out-004` answerable=False latency=15.80ms context=787 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 1. 为什么需要索引
- `med-neg-out-005` answerable=False latency=15.42ms context=671 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 2. Bi-Encoder 与 Cross-Encoder > Cross-Encoder
- `med-neg-out-006` answerable=False latency=16.17ms context=590 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 核心概念
- `med-neg-out-007` answerable=False latency=14.71ms context=695 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\02-fastapi-lifecycle.md :: FastAPI Lifespan 与资源生命周期 > 实现要点与工程实践
- `med-neg-out-008` answerable=False latency=15.12ms context=865 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT

### hierarchical_hybrid

- `med-gum-001` answerable=True latency=67.69ms context=1339 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\01-口腔健康-刷牙牙龈出血与牙龈炎.md :: 刷牙时牙龈出血：常见原因、处理方法与就医信号 > 核心结论
- `med-gum-002` answerable=True latency=72.70ms context=1476 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\01-口腔健康-刷牙牙龈出血与牙龈炎.md :: 刷牙时牙龈出血：常见原因、处理方法与就医信号 > 用户常见问法
- `med-gum-003` answerable=True latency=71.34ms context=1405 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\01-口腔健康-刷牙牙龈出血与牙龈炎.md :: 刷牙时牙龈出血：常见原因、处理方法与就医信号 > 补充知识：牙龈炎的形成、护理与评估 > 持续出血的进一步判断
- `med-tooth-001` answerable=True latency=66.39ms context=1125 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\02-口腔健康-牙痛与牙齿敏感.md :: 牙痛与牙齿敏感：原因辨别、临时护理和牙科急症 > 常见原因及线索 > 牙本质敏感
- `med-tooth-002` answerable=True latency=69.13ms context=1766 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\02-口腔健康-牙痛与牙齿敏感.md :: 牙痛与牙齿敏感：原因辨别、临时护理和牙科急症 > 核心结论
- `med-tooth-003` answerable=True latency=72.24ms context=2248 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\02-口腔健康-牙痛与牙齿敏感.md :: 牙痛与牙齿敏感：原因辨别、临时护理和牙科急症 > 给问答 Agent 的回答要点
- `med-head-001` answerable=True latency=68.15ms context=1270 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 常见原因 > 偏头痛
- `med-head-002` answerable=True latency=72.37ms context=1700 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 核心结论
- `med-head-003` answerable=True latency=65.30ms context=2500 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 何时预约就医
- `med-fever-001` answerable=True latency=69.08ms context=1788 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 如何观察
- `med-fever-002` answerable=True latency=69.05ms context=1421 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 如何观察
- `med-fever-003` answerable=True latency=79.49ms context=1956 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 何时尽快就医或急诊
- `med-cough-001` answerable=True latency=69.47ms context=1616 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 常见原因 > 上呼吸道感染及感染后咳嗽
- `med-cough-002` answerable=True latency=66.56ms context=1266 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 常见原因 > 哮喘
- `med-cough-003` answerable=True latency=70.44ms context=2144 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 需要了解的信息
- `med-throat-001` answerable=True latency=73.35ms context=965 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\06-呼吸系统-咽喉痛.md :: 咽喉痛：病毒感染、链球菌咽炎与需要就医的情况 > 常见原因 > 病毒性咽炎
- `med-throat-002` answerable=True latency=78.03ms context=1620 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\06-呼吸系统-咽喉痛.md :: 咽喉痛：病毒感染、链球菌咽炎与需要就医的情况 > 常见原因 > 链球菌性咽炎
- `med-throat-003` answerable=True latency=89.67ms context=1021 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\06-呼吸系统-咽喉痛.md :: 咽喉痛：病毒感染、链球菌咽炎与需要就医的情况 > 核心结论
- `med-stomach-001` answerable=True latency=77.76ms context=1453 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\07-消化系统-胃痛反酸与消化不良.md :: 胃痛、反酸与消化不良：常见原因和就医判断 > 常见原因 > 功能性消化不良
- `med-stomach-002` answerable=True latency=70.36ms context=1209 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\07-消化系统-胃痛反酸与消化不良.md :: 胃痛、反酸与消化不良：常见原因和就医判断 > 常见原因 > 胃食管反流
- `med-stomach-003` answerable=True latency=76.73ms context=2368 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\07-消化系统-胃痛反酸与消化不良.md :: 胃痛、反酸与消化不良：常见原因和就医判断 > 补充知识：症状模式、检查与生活方式 > 场景化问答
- `med-diarrhea-001` answerable=True latency=69.78ms context=1808 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\08-消化系统-腹泻呕吐与脱水.md :: 腹泻、呕吐与脱水：补液原则和危险信号 > 给问答 Agent 的回答要点
- `med-diarrhea-002` answerable=True latency=72.73ms context=1924 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\08-消化系统-腹泻呕吐与脱水.md :: 腹泻、呕吐与脱水：补液原则和危险信号 > 脱水表现
- `med-diarrhea-003` answerable=True latency=69.57ms context=2338 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\08-消化系统-腹泻呕吐与脱水.md :: 腹泻、呕吐与脱水：补液原则和危险信号 > 补充知识：腹泻描述、补液机制与用药边界 > 场景化问答
- `med-bp-001` answerable=True latency=67.34ms context=2215 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 正确测量家庭血压
- `med-bp-002` answerable=True latency=69.40ms context=2502 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 补充知识：血压测量、长期风险与随访 > 诊断需要规范测量而不是单次判断
- `med-bp-003` answerable=True latency=76.44ms context=2581 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 日常管理
- `med-diabetes-001` answerable=True latency=69.32ms context=1420 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 用户常见问法
- `med-diabetes-002` answerable=True latency=81.91ms context=1835 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 诊断与监测
- `med-diabetes-003` answerable=True latency=76.68ms context=2469 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 补充知识：糖尿病类型、检查解释与并发症管理 > 低血糖与高血糖风险管理
- `med-emergency-001` answerable=True latency=79.75ms context=2243 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 胸痛危险信号
- `med-emergency-002` answerable=True latency=88.68ms context=1851 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 脑卒中警讯：FAST
- `med-emergency-003` answerable=True latency=67.55ms context=1756 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 现场应该做什么
- `med-meds-001` answerable=True latency=65.30ms context=1308 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 常见风险 > 重复成分
- `med-meds-002` answerable=True latency=72.04ms context=1761 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 常见风险 > 非甾体抗炎药（NSAIDs）
- `med-meds-003` answerable=True latency=74.83ms context=2199 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 特殊人群
- `med-neg-near-001` answerable=False latency=72.87ms context=1904 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 用户常见问法
- `med-neg-near-002` answerable=False latency=66.93ms context=1391 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 用户常见问法
- `med-neg-near-003` answerable=False latency=76.04ms context=1930 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 常见原因 > 细菌感染
- `med-neg-near-004` answerable=False latency=91.22ms context=1379 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\epfl_guidelines\epfl_guideline_1f9a19a32f70.md :: Adverse Reactions > Clinical Trials Experience
- `med-neg-near-005` answerable=False latency=91.34ms context=657 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 何时预约就医
- `med-neg-near-006` answerable=False latency=88.44ms context=1026 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 1. 为什么需要离线评估
- `med-neg-near-007` answerable=False latency=83.30ms context=1041 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 常见原因 > 哮喘
- `med-neg-near-008` answerable=False latency=88.90ms context=3052 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 补充知识：血压测量、长期风险与随访 > 生活方式管理的具体方向
- `med-neg-out-001` answerable=False latency=80.76ms context=799 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `med-neg-out-002` answerable=False latency=80.18ms context=871 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\06-postgres-index.md :: PostgreSQL 索引与查询计划 > 核心概念
- `med-neg-out-003` answerable=False latency=83.16ms context=827 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `med-neg-out-004` answerable=False latency=80.71ms context=1612 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 4. 向量索引：FLAT、IVF 与 HNSW
- `med-neg-out-005` answerable=False latency=82.25ms context=673 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-multi-query.md :: Multi-Query Retrieval 多查询检索 > 核心概念
- `med-neg-out-006` answerable=False latency=75.02ms context=735 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 核心概念
- `med-neg-out-007` answerable=False latency=87.10ms context=701 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\02-fastapi-lifecycle.md :: FastAPI Lifespan 与资源生命周期 > 实现要点与工程实践
- `med-neg-out-008` answerable=False latency=80.95ms context=1503 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 4. 向量索引：FLAT、IVF 与 HNSW
