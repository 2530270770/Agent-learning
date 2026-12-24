# Hybrid Retrieval Evaluation

- Dataset: `eval/datasets/rag_qa_expanded.jsonl` (SHA256 `4877bb52f371d94ab80da2a92f50f10ef594638c895326ed9f7d5ab08196b996`)
- Queries: 143 (positive 95 / negative 48)
- Corpus: `data/raw/knowledge` (111 files; SHA256 `c309d3484ea46e381387ee7d1ad17f44a25bc7c6cf72828f0e8b9e7bd2b07852`)
- Dense backend: `milvus`
- Dense collection: `knowledge_chunks`
- Sparse collection: `knowledge_chunks_sparse`
- Embedding: `BAAI/bge-small-zh-v1.5` (512 dims)
- Top-K: `[1, 3, 5]`

## Retrieval quality and latency

| Mode | K | Precision@K | Precision@Returned | Recall@K | MRR | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse | 1 | 0.7579 | 0.7579 | 0.7526 | 0.7579 | 4.70 | 5.38 |
| sparse | 3 | 0.3088 | 0.3088 | 0.9158 | 0.8316 | 4.70 | 5.38 |
| sparse | 5 | 0.1895 | 0.1895 | 0.9368 | 0.8358 | 4.70 | 5.38 |
| hybrid | 1 | 0.7684 | 0.7684 | 0.7632 | 0.7684 | 28.03 | 39.19 |
| hybrid | 3 | 0.3158 | 0.3158 | 0.9368 | 0.8404 | 28.03 | 39.19 |
| hybrid | 5 | 0.1937 | 0.1937 | 0.9579 | 0.8446 | 28.03 | 39.19 |

## Hybrid vs Dense

| K | Metric | Dense | Hybrid | Absolute delta | Relative change |
|---:|---|---:|---:|---:|---:|

## Interpretation and limitations

- Dense retrieves semantic neighbors; BM25 complements it with exact terms such as class/function names, config keys, error codes and version strings.
- Hybrid runs Dense and Sparse concurrently, retrieves a wider candidate pool in each branch, then fuses ranks with RRF. All modes return the same final Top-K.
- Recall@K measures recovery of labeled relevant sections; MRR measures how early the first relevant result appears; Precision@K uses fixed K as denominator.
- Absolute delta = Hybrid - Dense. Relative change = (Hybrid - Dense) / Dense. Relative change is N/A when Dense is zero.
- Latency includes retrieval calls (embedding, Milvus query and RRF) but not LLM generation. One warm-up call per mode is excluded.
- No shared min_score is applied: dense IP/COSINE, BM25 and RRF scores have different scales. RRF is rank-derived, not a probability.
- This ranking-only experiment does not report FPR: no abstention threshold has been calibrated. Calibrate separate thresholds on a validation set before reporting FPR / Abstention.
- Negative Top-1 scores are diagnostic only and must not be compared across retrieval modes.
- Dataset and corpus fingerprints are recorded. Conclusions apply only to this corpus and labeled query set; add exact-identifier, paraphrase, mixed-language and unanswerable cases before making broad claims.

## Configuration

```json
{
  "dense_backend": "milvus",
  "dense_collection": "knowledge_chunks",
  "sparse_collection": "knowledge_chunks_sparse",
  "embedding_model": "BAAI/bge-small-zh-v1.5",
  "embedding_dimension": 512,
  "dense_metric": "IP",
  "top_k": [
    1,
    3,
    5
  ],
  "modes": [
    "sparse",
    "hybrid"
  ],
  "min_score": null,
  "hybrid_candidate_multiplier": 2,
  "hybrid_rrf_k": 60,
  "warmup_per_mode": 1
}
```

## Per-query evidence

### sparse

- `k8s-pod-001` answerable=True latency=5.63ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-002` answerable=True latency=5.43ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-003` answerable=True latency=5.10ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-004` answerable=True latency=5.00ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-001` answerable=True latency=5.18ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-002` answerable=True latency=5.06ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-003` answerable=True latency=4.44ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-004` answerable=True latency=4.58ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-001` answerable=True latency=4.83ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-002` answerable=True latency=4.93ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-003` answerable=True latency=4.21ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-004` answerable=True latency=4.87ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-001` answerable=True latency=4.46ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-002` answerable=True latency=4.71ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-003` answerable=True latency=6.47ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-004` answerable=True latency=5.02ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的限制与注意事项
- `k8s-pod-005` answerable=True latency=4.85ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-006` answerable=True latency=4.24ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-007` answerable=True latency=5.37ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-pod-008` answerable=True latency=4.39ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-005` answerable=True latency=4.79ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-006` answerable=True latency=5.16ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-007` answerable=True latency=4.87ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-008` answerable=True latency=5.10ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-005` answerable=True latency=4.99ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-006` answerable=True latency=4.44ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-007` answerable=True latency=5.17ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-008` answerable=True latency=4.71ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-cm-005` answerable=True latency=5.20ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-006` answerable=True latency=4.83ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-007` answerable=True latency=4.42ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-008` answerable=True latency=5.22ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-001` answerable=False latency=4.55ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 核心概念
- `k8s-neg-002` answerable=False latency=4.80ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 核心概念
- `k8s-neg-003` answerable=False latency=5.19ms top1=data\raw\knowledge\rag\22-query-decomposition.md :: Query Decomposition 查询分解 > 实现要点与工程实践
- `k8s-neg-004` answerable=False latency=4.88ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-005` answerable=False latency=4.95ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-006` answerable=False latency=4.84ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-neg-007` answerable=False latency=4.41ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-neg-008` answerable=False latency=4.56ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-009` answerable=False latency=5.55ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 核心概念
- `k8s-neg-010` answerable=False latency=5.38ms top1=data\raw\knowledge\kubernetes\06-probes.md :: Kubernetes Liveness、Readiness 与 Startup Probe > 核心概念
- `k8s-neg-011` answerable=False latency=4.81ms top1=data\raw\knowledge\langchain\02-langgraph-persistence.md :: LangGraph Persistence：Checkpoint、Thread 与 Store > 1. 为什么 Agent 需要持久化
- `k8s-neg-012` answerable=False latency=4.87ms top1=data\raw\knowledge\milvus\19-aliases.md :: Milvus Collection Alias 集合别名 > 实现要点与工程实践
- `k8s-neg-013` answerable=False latency=4.30ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `k8s-neg-014` answerable=False latency=4.59ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-neg-015` answerable=False latency=4.59ms top1=data\raw\knowledge\infra\14-rate-limiting.md :: Rate Limiting 限流 > 核心概念
- `k8s-neg-016` answerable=False latency=4.08ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-neg-017` answerable=False latency=4.53ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `k8s-neg-018` answerable=False latency=4.62ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `k8s-neg-019` answerable=False latency=4.91ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-020` answerable=False latency=4.86ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 核心概念
- `cross-milvus-001` answerable=True latency=5.01ms top1=data\raw\knowledge\milvus\01-schema-design.md :: Milvus Schema 设计 > 核心概念
- `cross-milvus-002` answerable=True latency=4.80ms top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 1. Embedding 是什么
- `cross-milvus-003` answerable=True latency=5.03ms top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 3. 写入流程
- `cross-milvus-004` answerable=True latency=4.85ms top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 1. 设计目标
- `cross-milvus-005` answerable=True latency=5.64ms top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 6. 常见问题排查
- `cross-milvus-006` answerable=True latency=4.60ms top1=data\raw\knowledge\milvus\04-insert-upsert-delete.md :: Milvus Insert、Upsert 与 Delete > 核心概念
- `cross-milvus-007` answerable=True latency=5.28ms top1=data\raw\knowledge\milvus\04-insert-upsert-delete.md :: Milvus Insert、Upsert 与 Delete > 核心概念
- `cross-milvus-008` answerable=True latency=5.10ms top1=data\raw\knowledge\milvus\05-consistency-level.md :: Milvus Consistency Level 一致性级别 > 核心概念
- `cross-milvus-009` answerable=True latency=5.05ms top1=data\raw\knowledge\milvus\18-partition-key.md :: Milvus Partition Key 多租户路由 > 实现要点与工程实践
- `cross-milvus-010` answerable=True latency=5.15ms top1=data\raw\knowledge\milvus\14-filtered-search.md :: Milvus Filtered Search 过滤向量检索 > 实现要点与工程实践
- `cross-milvus-011` answerable=True latency=4.80ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 6. 项目实验建议
- `cross-milvus-012` answerable=True latency=4.95ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `cross-milvus-013` answerable=True latency=5.56ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 4. HNSW
- `cross-milvus-014` answerable=True latency=5.11ms top1=data\raw\knowledge\milvus\03-field-types.md :: Milvus Field Data Types > 核心概念
- `cross-milvus-015` answerable=True latency=5.07ms top1=data\raw\knowledge\milvus\05-consistency-level.md :: Milvus Consistency Level 一致性级别 > 核心概念
- `cross-rag-001` answerable=True latency=5.10ms top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 1. 为什么需要 Chunk
- `cross-rag-002` answerable=True latency=4.59ms top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 1. 为什么需要 Chunk
- `cross-rag-003` answerable=True latency=4.34ms top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 2. 常见切分策略 > Recursive Character Splitting
- `cross-rag-004` answerable=True latency=5.23ms top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 3. Chunk Size 与 Overlap 的权衡
- `cross-rag-005` answerable=True latency=4.58ms top1=data\raw\knowledge\rag\05-parent-child.md :: Parent-Child Retrieval 父子分块检索 > 核心概念
- `cross-rag-006` answerable=True latency=4.70ms top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 1. Embedding 是什么
- `cross-rag-007` answerable=True latency=4.69ms top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 2. 常见相似度度量 > Euclidean Distance（L2）
- `cross-rag-008` answerable=True latency=4.83ms top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 3. Dense Retrieval 的优势和局限
- `cross-rag-009` answerable=True latency=4.84ms top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 2. BM25 的组成
- `cross-rag-010` answerable=True latency=4.66ms top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 3. 倒排索引
- `cross-rag-011` answerable=True latency=4.54ms top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 3. 写入流程
- `cross-rag-012` answerable=True latency=4.94ms top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 2. 为什么不能直接相加原始分数
- `cross-rag-013` answerable=True latency=4.22ms top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 3. RRF 公式
- `cross-rag-014` answerable=True latency=5.05ms top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 5. 候选数量与最终 Top-K
- `cross-rag-015` answerable=True latency=5.03ms top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 6. 并发执行
- `cross-rag-016` answerable=True latency=5.02ms top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 2. Bi-Encoder 与 Cross-Encoder > Cross-Encoder
- `cross-rag-017` answerable=True latency=4.71ms top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 4. Context Builder
- `cross-rag-018` answerable=True latency=4.35ms top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 2. Recall@K
- `cross-rag-019` answerable=True latency=3.97ms top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 4. Mean Reciprocal Rank（MRR）
- `cross-rag-020` answerable=True latency=4.56ms top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 1. 为什么需要离线评估
- `cross-rag-021` answerable=True latency=3.97ms top1=data\raw\knowledge\rag\12-agentic-rag.md :: Agentic RAG 智能体检索 > 核心概念
- `cross-rag-022` answerable=True latency=4.88ms top1=data\raw\knowledge\rag\12-agentic-rag.md :: Agentic RAG 智能体检索 > 实现要点与工程实践
- `cross-agent-001` answerable=True latency=3.82ms top1=data\raw\knowledge\agent\02-react-pattern.md :: ReAct Agent 推理与行动模式 > 核心概念
- `cross-agent-002` answerable=True latency=4.43ms top1=data\raw\knowledge\agent\02-react-pattern.md :: ReAct Agent 推理与行动模式 > 实现要点与工程实践
- `cross-agent-003` answerable=True latency=4.56ms top1=data\raw\knowledge\agent\03-function-calling.md :: LLM Function Calling 工具调用 > 核心概念
- `cross-agent-004` answerable=True latency=4.65ms top1=data\raw\knowledge\langchain\01-langchain-agent-tools.md :: LangChain Agent、create_agent 与 Tool > 6. Streaming
- `cross-agent-005` answerable=True latency=4.75ms top1=data\raw\knowledge\agent\07-parallel-agents.md :: Parallel Agent 并行执行 > 实现要点与工程实践
- `cross-agent-006` answerable=True latency=3.81ms top1=data\raw\knowledge\agent\10-tool-retry.md :: Agent Tool Retry 与幂等性 > 核心概念
- `cross-agent-007` answerable=True latency=4.22ms top1=data\raw\knowledge\agent\10-tool-retry.md :: Agent Tool Retry 与幂等性 > 实现要点与工程实践
- `cross-agent-008` answerable=True latency=4.92ms top1=data\raw\knowledge\agent\01-prompt-injection-and-tool-security.md :: Agent Prompt Injection 与 Tool 安全 > 3. Tool 安全原则 > 服务端授权
- `cross-lc-001` answerable=True latency=3.85ms top1=data\raw\knowledge\langchain\03-retriever-interface.md :: LangChain Retriever 抽象 > 核心概念
- `cross-lc-002` answerable=True latency=4.45ms top1=data\raw\knowledge\langchain\03-retriever-interface.md :: LangChain Retriever 抽象 > 实现要点与工程实践
- `cross-lc-003` answerable=True latency=4.44ms top1=data\raw\knowledge\langchain\03-retriever-interface.md :: LangChain Retriever 抽象 > 核心概念
- `cross-lc-004` answerable=True latency=4.30ms top1=data\raw\knowledge\langchain\08-vectorstore-abstraction.md :: LangChain Vector Store 抽象 > 核心概念
- `cross-lc-005` answerable=True latency=4.63ms top1=data\raw\knowledge\langchain\11-structured-output.md :: LangChain Structured Output 结构化输出 > 核心概念
- `cross-lc-006` answerable=True latency=4.82ms top1=data\raw\knowledge\agent\09-tool-schema.md :: Agent Tool Schema 设计 > 实现要点与工程实践
- `cross-lc-007` answerable=True latency=4.42ms top1=data\raw\knowledge\langchain\02-lcel.md :: LangChain Expression Language（LCEL） > 实现要点与工程实践
- `cross-lc-008` answerable=True latency=4.05ms top1=data\raw\knowledge\langchain\04-document-object.md :: LangChain Document 数据结构 > 核心概念
- `cross-infra-001` answerable=True latency=4.42ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `cross-infra-002` answerable=True latency=4.73ms top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 核心概念
- `cross-infra-003` answerable=True latency=4.27ms top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 核心概念
- `cross-infra-004` answerable=True latency=4.25ms top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 实现要点与工程实践
- `cross-infra-005` answerable=True latency=4.44ms top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 核心概念
- `cross-infra-006` answerable=True latency=4.28ms top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 实现要点与工程实践
- `cross-infra-007` answerable=True latency=4.57ms top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 核心概念
- `cross-infra-008` answerable=True latency=4.02ms top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 实现要点与工程实践
- `cross-infra-009` answerable=True latency=4.49ms top1=data\raw\knowledge\infra\02-fastapi-lifecycle.md :: FastAPI Lifespan 与资源生命周期 > 核心概念
- `cross-infra-010` answerable=True latency=4.34ms top1=data\raw\knowledge\infra\01-http-api.md :: HTTP API 基础与 REST 设计 > 核心概念
- `cross-neg-001` answerable=False latency=5.27ms top1=data\raw\knowledge\milvus\08-shards.md :: Milvus Shards 分片 > 参考资料
- `cross-neg-002` answerable=False latency=4.20ms top1=data\raw\knowledge\milvus\18-partition-key.md :: Milvus Partition Key 多租户路由 > 核心概念
- `cross-neg-003` answerable=False latency=4.91ms top1=data\raw\knowledge\langchain\14-state-schema.md :: LangGraph State 与 State Schema > 核心概念
- `cross-neg-004` answerable=False latency=4.59ms top1=data\raw\knowledge\langchain\02-langgraph-persistence.md :: LangGraph Persistence：Checkpoint、Thread 与 Store > 3. Checkpointer
- `cross-neg-005` answerable=False latency=4.11ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `cross-neg-006` answerable=False latency=4.62ms top1=data\raw\knowledge\langchain\14-state-schema.md :: LangGraph State 与 State Schema > 核心概念
- `cross-neg-007` answerable=False latency=4.18ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `cross-neg-008` answerable=False latency=3.66ms top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 2. 常见相似度度量 > Euclidean Distance（L2）
- `cross-neg-009` answerable=False latency=4.88ms top1=data\raw\knowledge\agent\11-guardrails.md :: Agent Guardrails 输入输出护栏 > 核心概念
- `cross-neg-010` answerable=False latency=4.70ms top1=data\raw\knowledge\langchain\05-document-loaders.md :: LangChain Document Loaders > 核心概念
- `cross-neg-011` answerable=False latency=6.07ms top1=data\raw\knowledge\langchain\15-short-long-memory.md :: LangGraph Short-term 与 Long-term Memory > 核心概念
- `cross-neg-012` answerable=False latency=4.77ms top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 4. 去重与身份
- `cross-neg-013` answerable=False latency=4.27ms top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 6. 并发执行
- `cross-neg-014` answerable=False latency=4.79ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `cross-neg-015` answerable=False latency=4.68ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `cross-neg-016` answerable=False latency=4.60ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `cross-neg-017` answerable=False latency=3.44ms top1=data\raw\knowledge\milvus\12-segment.md :: Milvus Segment 与查询执行 > 实现要点与工程实践
- `cross-neg-018` answerable=False latency=4.18ms top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 2. Bi-Encoder 与 Cross-Encoder > Bi-Encoder
- `cross-neg-019` answerable=False latency=4.56ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 4. HNSW
- `cross-neg-020` answerable=False latency=4.40ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `cross-neg-021` answerable=False latency=4.11ms top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 2. Bi-Encoder 与 Cross-Encoder > Bi-Encoder
- `cross-neg-022` answerable=False latency=4.37ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `cross-neg-023` answerable=False latency=4.42ms top1=data\raw\knowledge\rag\09-graph-rag.md :: GraphRAG 知识图谱增强检索 > 核心概念
- `cross-neg-024` answerable=False latency=4.17ms top1=data\raw\knowledge\langchain\14-state-schema.md :: LangGraph State 与 State Schema > 核心概念
- `cross-neg-025` answerable=False latency=4.10ms top1=data\raw\knowledge\rag\11-sql-rag.md :: Text-to-SQL 与 SQL RAG > 核心概念
- `cross-neg-026` answerable=False latency=4.81ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `cross-neg-027` answerable=False latency=3.78ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `cross-neg-028` answerable=False latency=4.54ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod

### hybrid

- `k8s-pod-001` answerable=True latency=25.08ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-002` answerable=True latency=24.81ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-pod-003` answerable=True latency=26.66ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-004` answerable=True latency=41.48ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-001` answerable=True latency=27.32ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-002` answerable=True latency=28.86ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-003` answerable=True latency=27.07ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-004` answerable=True latency=28.09ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-001` answerable=True latency=28.75ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-002` answerable=True latency=27.35ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-003` answerable=True latency=27.14ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-004` answerable=True latency=28.21ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-001` answerable=True latency=26.79ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-002` answerable=True latency=27.50ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-003` answerable=True latency=27.07ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-004` answerable=True latency=28.03ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的限制与注意事项
- `k8s-pod-005` answerable=True latency=29.37ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-006` answerable=True latency=27.14ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-007` answerable=True latency=27.92ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-008` answerable=True latency=25.64ms top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `k8s-svc-005` answerable=True latency=26.81ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-006` answerable=True latency=25.40ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-007` answerable=True latency=25.94ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-008` answerable=True latency=27.18ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-005` answerable=True latency=27.06ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-006` answerable=True latency=28.71ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-007` answerable=True latency=28.02ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-008` answerable=True latency=29.30ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-005` answerable=True latency=27.56ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-006` answerable=True latency=26.72ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-007` answerable=True latency=28.42ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-008` answerable=True latency=29.00ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-001` answerable=False latency=27.95ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 建议验证
- `k8s-neg-002` answerable=False latency=42.44ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-003` answerable=False latency=46.19ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-neg-004` answerable=False latency=33.75ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-005` answerable=False latency=31.64ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-006` answerable=False latency=33.37ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-neg-007` answerable=False latency=28.24ms top1=data\raw\knowledge\rag\16-retrieval-cache.md :: Retrieval Cache 检索缓存 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-008` answerable=False latency=30.93ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-009` answerable=False latency=28.06ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-neg-010` answerable=False latency=27.95ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-neg-011` answerable=False latency=28.17ms top1=data\raw\knowledge\infra\05-redis-cache.md :: Redis 缓存基础 > 核心概念
- `k8s-neg-012` answerable=False latency=26.94ms top1=data\raw\knowledge\infra\06-postgres-index.md :: PostgreSQL 索引与查询计划 > 实现要点与工程实践
- `k8s-neg-013` answerable=False latency=24.22ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `k8s-neg-014` answerable=False latency=26.93ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-neg-015` answerable=False latency=27.80ms top1=data\raw\knowledge\rag\06-sentence-window.md :: Sentence Window Retrieval 句子窗口检索 > 实现要点与工程实践
- `k8s-neg-016` answerable=False latency=28.47ms top1=data\raw\knowledge\rag\02-multi-query.md :: Multi-Query Retrieval 多查询检索 > 参考资料
- `k8s-neg-017` answerable=False latency=26.66ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `k8s-neg-018` answerable=False latency=30.92ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `k8s-neg-019` answerable=False latency=31.19ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-020` answerable=False latency=29.99ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 实现要点与工程实践
- `cross-milvus-001` answerable=True latency=27.54ms top1=data\raw\knowledge\milvus\01-schema-design.md :: Milvus Schema 设计 > 核心概念
- `cross-milvus-002` answerable=True latency=28.24ms top1=data\raw\knowledge\milvus\12-segment.md :: Milvus Segment 与查询执行 > 建议验证
- `cross-milvus-003` answerable=True latency=27.77ms top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 1. 设计目标
- `cross-milvus-004` answerable=True latency=26.72ms top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 1. 设计目标
- `cross-milvus-005` answerable=True latency=27.03ms top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 6. 常见问题排查
- `cross-milvus-006` answerable=True latency=25.86ms top1=data\raw\knowledge\milvus\04-insert-upsert-delete.md :: Milvus Insert、Upsert 与 Delete > 核心概念
- `cross-milvus-007` answerable=True latency=27.95ms top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 5. 解析质量注意事项
- `cross-milvus-008` answerable=True latency=28.73ms top1=data\raw\knowledge\milvus\05-consistency-level.md :: Milvus Consistency Level 一致性级别 > 核心概念
- `cross-milvus-009` answerable=True latency=27.88ms top1=data\raw\knowledge\milvus\14-filtered-search.md :: Milvus Filtered Search 过滤向量检索 > 核心概念
- `cross-milvus-010` answerable=True latency=27.62ms top1=data\raw\knowledge\milvus\14-filtered-search.md :: Milvus Filtered Search 过滤向量检索 > 实现要点与工程实践
- `cross-milvus-011` answerable=True latency=29.80ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 6. 项目实验建议
- `cross-milvus-012` answerable=True latency=27.51ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 6. 项目实验建议
- `cross-milvus-013` answerable=True latency=27.62ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 4. HNSW
- `cross-milvus-014` answerable=True latency=28.38ms top1=data\raw\knowledge\milvus\03-field-types.md :: Milvus Field Data Types > 核心概念
- `cross-milvus-015` answerable=True latency=26.93ms top1=data\raw\knowledge\milvus\05-consistency-level.md :: Milvus Consistency Level 一致性级别 > 核心概念
- `cross-rag-001` answerable=True latency=27.61ms top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 1. 为什么需要 Chunk
- `cross-rag-002` answerable=True latency=26.12ms top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 2. 常见切分策略 > Markdown 标题感知切分
- `cross-rag-003` answerable=True latency=28.29ms top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 2. 常见切分策略 > Recursive Character Splitting
- `cross-rag-004` answerable=True latency=27.66ms top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 3. Chunk Size 与 Overlap 的权衡
- `cross-rag-005` answerable=True latency=29.31ms top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 4. 父子 Chunk 思路
- `cross-rag-006` answerable=True latency=27.97ms top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 1. Embedding 是什么
- `cross-rag-007` answerable=True latency=29.06ms top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 2. 常见相似度度量 > Euclidean Distance（L2）
- `cross-rag-008` answerable=True latency=28.15ms top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 3. Dense Retrieval 的优势和局限
- `cross-rag-009` answerable=True latency=27.67ms top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 2. BM25 的组成
- `cross-rag-010` answerable=True latency=26.58ms top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 3. 倒排索引
- `cross-rag-011` answerable=True latency=27.71ms top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 4. Analyzer 的作用
- `cross-rag-012` answerable=True latency=26.47ms top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 2. 为什么不能直接相加原始分数
- `cross-rag-013` answerable=True latency=29.54ms top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 3. RRF 公式
- `cross-rag-014` answerable=True latency=29.98ms top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 5. 候选数量与最终 Top-K
- `cross-rag-015` answerable=True latency=41.50ms top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 6. 并发执行
- `cross-rag-016` answerable=True latency=28.45ms top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 2. Bi-Encoder 与 Cross-Encoder > Cross-Encoder
- `cross-rag-017` answerable=True latency=28.04ms top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 4. Context Builder
- `cross-rag-018` answerable=True latency=27.04ms top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 2. Recall@K
- `cross-rag-019` answerable=True latency=27.33ms top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 4. Mean Reciprocal Rank（MRR）
- `cross-rag-020` answerable=True latency=28.20ms top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 1. 为什么需要离线评估
- `cross-rag-021` answerable=True latency=27.52ms top1=data\raw\knowledge\rag\12-agentic-rag.md :: Agentic RAG 智能体检索 > 核心概念
- `cross-rag-022` answerable=True latency=27.18ms top1=data\raw\knowledge\rag\12-agentic-rag.md :: Agentic RAG 智能体检索 > 实现要点与工程实践
- `cross-agent-001` answerable=True latency=27.41ms top1=data\raw\knowledge\agent\02-react-pattern.md :: ReAct Agent 推理与行动模式 > 核心概念
- `cross-agent-002` answerable=True latency=28.22ms top1=data\raw\knowledge\agent\02-react-pattern.md :: ReAct Agent 推理与行动模式 > 实现要点与工程实践
- `cross-agent-003` answerable=True latency=26.85ms top1=data\raw\knowledge\agent\03-function-calling.md :: LLM Function Calling 工具调用 > 实现要点与工程实践
- `cross-agent-004` answerable=True latency=27.45ms top1=data\raw\knowledge\langchain\01-langchain-agent-tools.md :: LangChain Agent、create_agent 与 Tool > 2. Agent Loop
- `cross-agent-005` answerable=True latency=29.63ms top1=data\raw\knowledge\agent\07-parallel-agents.md :: Parallel Agent 并行执行 > 实现要点与工程实践
- `cross-agent-006` answerable=True latency=28.13ms top1=data\raw\knowledge\agent\10-tool-retry.md :: Agent Tool Retry 与幂等性 > 核心概念
- `cross-agent-007` answerable=True latency=27.28ms top1=data\raw\knowledge\agent\10-tool-retry.md :: Agent Tool Retry 与幂等性 > 实现要点与工程实践
- `cross-agent-008` answerable=True latency=25.69ms top1=data\raw\knowledge\agent\01-prompt-injection-and-tool-security.md :: Agent Prompt Injection 与 Tool 安全 > 3. Tool 安全原则 > 最小权限
- `cross-lc-001` answerable=True latency=28.36ms top1=data\raw\knowledge\langchain\03-retriever-interface.md :: LangChain Retriever 抽象 > 建议验证
- `cross-lc-002` answerable=True latency=28.75ms top1=data\raw\knowledge\langchain\03-retriever-interface.md :: LangChain Retriever 抽象 > 实现要点与工程实践
- `cross-lc-003` answerable=True latency=27.71ms top1=data\raw\knowledge\langchain\08-vectorstore-abstraction.md :: LangChain Vector Store 抽象 > 核心概念
- `cross-lc-004` answerable=True latency=28.16ms top1=data\raw\knowledge\milvus\19-aliases.md :: Milvus Collection Alias 集合别名 > 与 RAG Knowledge Agent 的联系
- `cross-lc-005` answerable=True latency=27.79ms top1=data\raw\knowledge\langchain\11-structured-output.md :: LangChain Structured Output 结构化输出 > 核心概念
- `cross-lc-006` answerable=True latency=27.74ms top1=data\raw\knowledge\agent\09-tool-schema.md :: Agent Tool Schema 设计 > 实现要点与工程实践
- `cross-lc-007` answerable=True latency=26.86ms top1=data\raw\knowledge\langchain\02-lcel.md :: LangChain Expression Language（LCEL） > 实现要点与工程实践
- `cross-lc-008` answerable=True latency=27.97ms top1=data\raw\knowledge\langchain\04-document-object.md :: LangChain Document 数据结构 > 核心概念
- `cross-infra-001` answerable=True latency=27.99ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `cross-infra-002` answerable=True latency=27.62ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `cross-infra-003` answerable=True latency=27.83ms top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 核心概念
- `cross-infra-004` answerable=True latency=28.21ms top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 实现要点与工程实践
- `cross-infra-005` answerable=True latency=27.66ms top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 实现要点与工程实践
- `cross-infra-006` answerable=True latency=27.41ms top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 实现要点与工程实践
- `cross-infra-007` answerable=True latency=29.08ms top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 核心概念
- `cross-infra-008` answerable=True latency=26.99ms top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 实现要点与工程实践
- `cross-infra-009` answerable=True latency=28.34ms top1=data\raw\knowledge\infra\02-fastapi-lifecycle.md :: FastAPI Lifespan 与资源生命周期 > 核心概念
- `cross-infra-010` answerable=True latency=28.96ms top1=data\raw\knowledge\infra\01-http-api.md :: HTTP API 基础与 REST 设计 > 核心概念
- `cross-neg-001` answerable=False latency=26.39ms top1=data\raw\knowledge\milvus\08-shards.md :: Milvus Shards 分片 > 核心概念
- `cross-neg-002` answerable=False latency=27.38ms top1=data\raw\knowledge\milvus\07-partitions.md :: Milvus Partitions 分区 > 实现要点与工程实践
- `cross-neg-003` answerable=False latency=26.46ms top1=data\raw\knowledge\infra\05-redis-cache.md :: Redis 缓存基础 > 与 RAG Knowledge Agent 的联系
- `cross-neg-004` answerable=False latency=28.23ms top1=data\raw\knowledge\langchain\02-langgraph-persistence.md :: LangGraph Persistence：Checkpoint、Thread 与 Store > 3. Checkpointer
- `cross-neg-005` answerable=False latency=29.56ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `cross-neg-006` answerable=False latency=28.09ms top1=data\raw\knowledge\langchain\15-short-long-memory.md :: LangGraph Short-term 与 Long-term Memory > 参考资料
- `cross-neg-007` answerable=False latency=27.06ms top1=data\raw\knowledge\langchain\07-embedding-interface.md :: LangChain Embeddings 接口 > 与 RAG Knowledge Agent 的联系
- `cross-neg-008` answerable=False latency=29.13ms top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `cross-neg-009` answerable=False latency=28.66ms top1=data\raw\knowledge\rag\21-retrieval-routing.md :: Retrieval Routing 检索路由 > 实现要点与工程实践
- `cross-neg-010` answerable=False latency=36.37ms top1=data\raw\knowledge\rag\25-index-versioning.md :: RAG Index Versioning 知识库索引版本管理 > 实现要点与工程实践
- `cross-neg-011` answerable=False latency=29.83ms top1=data\raw\knowledge\agent\01-prompt-injection-and-tool-security.md :: Agent Prompt Injection 与 Tool 安全 > 3. Tool 安全原则 > 资源限制
- `cross-neg-012` answerable=False latency=37.94ms top1=data\raw\knowledge\agent\11-guardrails.md :: Agent Guardrails 输入输出护栏 > 实现要点与工程实践
- `cross-neg-013` answerable=False latency=35.06ms top1=data\raw\knowledge\rag\15-adaptive-retrieval.md :: Adaptive Retrieval 自适应检索 > 实现要点与工程实践
- `cross-neg-014` answerable=False latency=36.24ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `cross-neg-015` answerable=False latency=48.48ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 实现要点与工程实践
- `cross-neg-016` answerable=False latency=47.06ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `cross-neg-017` answerable=False latency=31.99ms top1=data\raw\knowledge\kubernetes\06-probes.md :: Kubernetes Liveness、Readiness 与 Startup Probe > 实现要点与工程实践
- `cross-neg-018` answerable=False latency=37.95ms top1=data\raw\knowledge\milvus\13-scalar-index.md :: Milvus Scalar Index 标量索引 > 核心概念
- `cross-neg-019` answerable=False latency=32.26ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 4. HNSW
- `cross-neg-020` answerable=False latency=33.25ms top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 4. 查询流程
- `cross-neg-021` answerable=False latency=32.61ms top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 2. Bi-Encoder 与 Cross-Encoder > Bi-Encoder
- `cross-neg-022` answerable=False latency=49.60ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `cross-neg-023` answerable=False latency=33.82ms top1=data\raw\knowledge\langchain\08-vectorstore-abstraction.md :: LangChain Vector Store 抽象 > 实现要点与工程实践
- `cross-neg-024` answerable=False latency=39.33ms top1=data\raw\knowledge\langchain\01-langchain-agent-tools.md :: LangChain Agent、create_agent 与 Tool > 6. Streaming
- `cross-neg-025` answerable=False latency=35.09ms top1=data\raw\knowledge\langchain\03-retriever-interface.md :: LangChain Retriever 抽象 > 实现要点与工程实践
- `cross-neg-026` answerable=False latency=31.04ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `cross-neg-027` answerable=False latency=29.99ms top1=data\raw\knowledge\infra\02-fastapi-lifecycle.md :: FastAPI Lifespan 与资源生命周期 > 实现要点与工程实践
- `cross-neg-028` answerable=False latency=29.24ms top1=data\raw\knowledge\infra\07-docker-networking.md :: Docker 网络与容器通信 > 与 RAG Knowledge Agent 的联系
