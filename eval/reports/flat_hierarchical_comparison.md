# Flat Hybrid vs Hierarchical Hybrid 对照实验

- 实验时间（UTC）：2026-12-24T13:53:42.847713+00:00
- Git commit：054190045034cbdc32e57dc993a3c1923b02db39
- Dataset：`eval/datasets/rag_qa_expanded.jsonl`
- Dataset SHA256：`4877bb52f371d94ab80da2a92f50f10ef594638c895326ed9f7d5ab08196b996`
- Query：143（正样本 95 / 负样本 48）
- Corpus SHA256：`f2f800e9e6065681745bafdb210b7db2a9a3326a0c96243df0acaf1652485d21`
- Top-K：[1, 3, 5]；重复轮数：5

## 核心指标

| 检索方案 | K | Precision@K | Precision@Returned | Recall@K | MRR |
|---|---:|---:|---:|---:|---:|
| flat_hybrid | 1 | 0.7789 | 0.7789 | 0.7737 | 0.7789 |
| flat_hybrid | 3 | 0.3193 | 0.3193 | 0.9474 | 0.8526 |
| flat_hybrid | 5 | 0.1958 | 0.1958 | 0.9684 | 0.8579 |
| hierarchical_hybrid | 1 | 0.6632 | 0.6632 | 0.6579 | 0.6632 |
| hierarchical_hybrid | 3 | 0.3088 | 0.3088 | 0.9158 | 0.7719 |
| hierarchical_hybrid | 5 | 0.1916 | 0.1916 | 0.9474 | 0.7798 |

## 延迟与上下文成本

| 检索方案 | P50 (ms) | P95 (ms) | 平均上下文 Token | P95 Token |
|---|---:|---:|---:|---:|
| flat_hybrid | 12.22 | 38.07 | 567.4 | 714.6 |
| hierarchical_hybrid | 34.41 | 78.00 | 684.8 | 1007.5 |

## Auto-merging 统计

| 指标 | Hierarchical Hybrid |
|---|---:|
| 发生合并的 Query 数 | 17 |
| Query Merge Rate | 11.89% |
| 合并 Parent 总数 | 19 |
| 平均每 Query 合并 Parent 数 | 0.13 |
| 被 Parent 替代的 Leaf 数 | 39 |
| Leaf 压缩率 | 1.36% |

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
  "merge_threshold": 0.5,
  "min_children_to_merge": 2,
  "top_k": [
    1,
    3,
    5
  ],
  "min_score": null,
  "context_budget": 10000,
  "repeats": 5,
  "warmup_per_retriever": 1
}
```

## Per-query 结果

### flat_hybrid

- `k8s-pod-001` answerable=True latency=13.34ms context=647 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-002` answerable=True latency=11.95ms context=635 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-pod-003` answerable=True latency=10.92ms context=663 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-004` answerable=True latency=11.99ms context=677 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-001` answerable=True latency=12.30ms context=637 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-002` answerable=True latency=10.88ms context=673 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-003` answerable=True latency=12.41ms context=622 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-004` answerable=True latency=11.41ms context=574 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-001` answerable=True latency=12.18ms context=599 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-002` answerable=True latency=12.63ms context=663 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-003` answerable=True latency=12.49ms context=656 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-004` answerable=True latency=12.88ms context=666 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-001` answerable=True latency=14.43ms context=613 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-002` answerable=True latency=12.40ms context=629 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-003` answerable=True latency=13.18ms context=583 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-004` answerable=True latency=13.05ms context=594 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的限制与注意事项
- `k8s-pod-005` answerable=True latency=12.57ms context=639 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-006` answerable=True latency=11.38ms context=672 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-007` answerable=True latency=12.74ms context=661 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-008` answerable=True latency=11.73ms context=554 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `k8s-svc-005` answerable=True latency=11.06ms context=634 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-006` answerable=True latency=13.11ms context=640 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-007` answerable=True latency=11.67ms context=455 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-008` answerable=True latency=12.97ms context=584 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-005` answerable=True latency=11.88ms context=578 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-006` answerable=True latency=11.50ms context=677 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-007` answerable=True latency=11.33ms context=648 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-008` answerable=True latency=12.73ms context=662 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-005` answerable=True latency=12.00ms context=635 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-006` answerable=True latency=12.67ms context=583 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-007` answerable=True latency=13.07ms context=557 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-008` answerable=True latency=11.80ms context=639 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-001` answerable=False latency=12.01ms context=457 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 建议验证
- `k8s-neg-002` answerable=False latency=12.46ms context=494 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-003` answerable=False latency=12.86ms context=595 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-neg-004` answerable=False latency=11.79ms context=555 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-005` answerable=False latency=12.61ms context=624 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-006` answerable=False latency=13.73ms context=601 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-neg-007` answerable=False latency=13.85ms context=573 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\07-docker-networking.md :: Docker 网络与容器通信 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-008` answerable=False latency=12.67ms context=485 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-009` answerable=False latency=11.21ms context=634 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-neg-010` answerable=False latency=12.08ms context=621 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-neg-011` answerable=False latency=11.56ms context=430 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\05-redis-cache.md :: Redis 缓存基础 > 核心概念
- `k8s-neg-012` answerable=False latency=11.48ms context=486 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\06-postgres-index.md :: PostgreSQL 索引与查询计划 > 实现要点与工程实践
- `k8s-neg-013` answerable=False latency=13.35ms context=474 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `k8s-neg-014` answerable=False latency=12.27ms context=656 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-neg-015` answerable=False latency=11.69ms context=478 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\06-sentence-window.md :: Sentence Window Retrieval 句子窗口检索 > 实现要点与工程实践
- `k8s-neg-016` answerable=False latency=12.14ms context=567 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 3. RRF 公式
- `k8s-neg-017` answerable=False latency=12.26ms context=711 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `k8s-neg-018` answerable=False latency=13.07ms context=508 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `k8s-neg-019` answerable=False latency=12.46ms context=580 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-020` answerable=False latency=11.41ms context=554 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 实现要点与工程实践
- `cross-milvus-001` answerable=True latency=11.72ms context=709 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-schema-design.md :: Milvus Schema 设计 > 核心概念
- `cross-milvus-002` answerable=True latency=13.16ms context=593 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-schema-design.md :: Milvus Schema 设计 > 实现要点与工程实践
- `cross-milvus-003` answerable=True latency=12.20ms context=723 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 1. 设计目标
- `cross-milvus-004` answerable=True latency=12.23ms context=585 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 1. 设计目标
- `cross-milvus-005` answerable=True latency=12.11ms context=812 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 6. 常见问题排查
- `cross-milvus-006` answerable=True latency=10.75ms context=517 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\04-insert-upsert-delete.md :: Milvus Insert、Upsert 与 Delete > 核心概念
- `cross-milvus-007` answerable=True latency=10.94ms context=542 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 5. 解析质量注意事项
- `cross-milvus-008` answerable=True latency=12.32ms context=491 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\05-consistency-level.md :: Milvus Consistency Level 一致性级别 > 核心概念
- `cross-milvus-009` answerable=True latency=12.85ms context=620 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\14-filtered-search.md :: Milvus Filtered Search 过滤向量检索 > 核心概念
- `cross-milvus-010` answerable=True latency=12.94ms context=444 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\14-filtered-search.md :: Milvus Filtered Search 过滤向量检索 > 实现要点与工程实践
- `cross-milvus-011` answerable=True latency=12.80ms context=716 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 6. 项目实验建议
- `cross-milvus-012` answerable=True latency=12.12ms context=755 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 6. 项目实验建议
- `cross-milvus-013` answerable=True latency=11.79ms context=560 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 4. HNSW
- `cross-milvus-014` answerable=True latency=11.44ms context=715 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\03-field-types.md :: Milvus Field Data Types > 核心概念
- `cross-milvus-015` answerable=True latency=13.44ms context=525 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\05-consistency-level.md :: Milvus Consistency Level 一致性级别 > 核心概念
- `cross-rag-001` answerable=True latency=12.65ms context=649 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 1. 为什么需要 Chunk
- `cross-rag-002` answerable=True latency=12.48ms context=660 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 2. 常见切分策略 > Markdown 标题感知切分
- `cross-rag-003` answerable=True latency=12.04ms context=493 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 2. 常见切分策略 > Recursive Character Splitting
- `cross-rag-004` answerable=True latency=12.41ms context=655 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 3. Chunk Size 与 Overlap 的权衡
- `cross-rag-005` answerable=True latency=11.15ms context=629 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 4. 父子 Chunk 思路
- `cross-rag-006` answerable=True latency=12.40ms context=546 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 1. Embedding 是什么
- `cross-rag-007` answerable=True latency=12.40ms context=634 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 2. 常见相似度度量 > Euclidean Distance（L2）
- `cross-rag-008` answerable=True latency=11.50ms context=727 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 3. Dense Retrieval 的优势和局限
- `cross-rag-009` answerable=True latency=13.28ms context=732 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 2. BM25 的组成
- `cross-rag-010` answerable=True latency=12.10ms context=562 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 3. 倒排索引
- `cross-rag-011` answerable=True latency=13.41ms context=668 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 4. Analyzer 的作用
- `cross-rag-012` answerable=True latency=12.67ms context=715 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 2. 为什么不能直接相加原始分数
- `cross-rag-013` answerable=True latency=12.00ms context=680 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 3. RRF 公式
- `cross-rag-014` answerable=True latency=11.85ms context=640 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 5. 候选数量与最终 Top-K
- `cross-rag-015` answerable=True latency=12.32ms context=621 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 6. 并发执行
- `cross-rag-016` answerable=True latency=12.72ms context=664 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 2. Bi-Encoder 与 Cross-Encoder > Cross-Encoder
- `cross-rag-017` answerable=True latency=12.97ms context=589 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 4. Context Builder
- `cross-rag-018` answerable=True latency=11.70ms context=502 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 2. Recall@K
- `cross-rag-019` answerable=True latency=12.10ms context=532 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 4. Mean Reciprocal Rank（MRR）
- `cross-rag-020` answerable=True latency=13.19ms context=637 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 1. 为什么需要离线评估
- `cross-rag-021` answerable=True latency=11.64ms context=560 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\12-agentic-rag.md :: Agentic RAG 智能体检索 > 核心概念
- `cross-rag-022` answerable=True latency=11.61ms context=526 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\12-agentic-rag.md :: Agentic RAG 智能体检索 > 实现要点与工程实践
- `cross-agent-001` answerable=True latency=11.78ms context=531 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\02-react-pattern.md :: ReAct Agent 推理与行动模式 > 核心概念
- `cross-agent-002` answerable=True latency=12.63ms context=552 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\02-react-pattern.md :: ReAct Agent 推理与行动模式 > 实现要点与工程实践
- `cross-agent-003` answerable=True latency=13.07ms context=494 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\03-function-calling.md :: LLM Function Calling 工具调用 > 实现要点与工程实践
- `cross-agent-004` answerable=True latency=12.24ms context=522 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\01-langchain-agent-tools.md :: LangChain Agent、create_agent 与 Tool > 2. Agent Loop
- `cross-agent-005` answerable=True latency=11.67ms context=538 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\07-parallel-agents.md :: Parallel Agent 并行执行 > 实现要点与工程实践
- `cross-agent-006` answerable=True latency=11.51ms context=481 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\10-tool-retry.md :: Agent Tool Retry 与幂等性 > 核心概念
- `cross-agent-007` answerable=True latency=12.51ms context=460 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\10-tool-retry.md :: Agent Tool Retry 与幂等性 > 实现要点与工程实践
- `cross-agent-008` answerable=True latency=11.74ms context=522 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\01-prompt-injection-and-tool-security.md :: Agent Prompt Injection 与 Tool 安全 > 3. Tool 安全原则 > 最小权限
- `cross-lc-001` answerable=True latency=12.64ms context=479 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\03-retriever-interface.md :: LangChain Retriever 抽象 > 建议验证
- `cross-lc-002` answerable=True latency=12.34ms context=511 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\03-retriever-interface.md :: LangChain Retriever 抽象 > 实现要点与工程实践
- `cross-lc-003` answerable=True latency=11.68ms context=418 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\08-vectorstore-abstraction.md :: LangChain Vector Store 抽象 > 核心概念
- `cross-lc-004` answerable=True latency=11.91ms context=458 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\19-aliases.md :: Milvus Collection Alias 集合别名 > 实现要点与工程实践
- `cross-lc-005` answerable=True latency=13.12ms context=455 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\11-structured-output.md :: LangChain Structured Output 结构化输出 > 核心概念
- `cross-lc-006` answerable=True latency=13.22ms context=419 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\09-tool-schema.md :: Agent Tool Schema 设计 > 实现要点与工程实践
- `cross-lc-007` answerable=True latency=11.72ms context=550 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\02-lcel.md :: LangChain Expression Language（LCEL） > 实现要点与工程实践
- `cross-lc-008` answerable=True latency=12.29ms context=430 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\04-document-object.md :: LangChain Document 数据结构 > 核心概念
- `cross-infra-001` answerable=True latency=12.64ms context=459 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `cross-infra-002` answerable=True latency=11.54ms context=457 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `cross-infra-003` answerable=True latency=12.62ms context=455 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 核心概念
- `cross-infra-004` answerable=True latency=12.01ms context=421 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 实现要点与工程实践
- `cross-infra-005` answerable=True latency=13.28ms context=441 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 实现要点与工程实践
- `cross-infra-006` answerable=True latency=12.34ms context=488 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 实现要点与工程实践
- `cross-infra-007` answerable=True latency=12.46ms context=499 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 核心概念
- `cross-infra-008` answerable=True latency=11.96ms context=424 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 实现要点与工程实践
- `cross-infra-009` answerable=True latency=12.19ms context=452 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\02-fastapi-lifecycle.md :: FastAPI Lifespan 与资源生命周期 > 核心概念
- `cross-infra-010` answerable=True latency=11.07ms context=471 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\01-http-api.md :: HTTP API 基础与 REST 设计 > 核心概念
- `cross-neg-001` answerable=False latency=10.56ms context=476 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\08-shards.md :: Milvus Shards 分片 > 核心概念
- `cross-neg-002` answerable=False latency=10.89ms context=533 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\07-partitions.md :: Milvus Partitions 分区 > 实现要点与工程实践
- `cross-neg-003` answerable=False latency=11.12ms context=452 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\05-redis-cache.md :: Redis 缓存基础 > 参考资料
- `cross-neg-004` answerable=False latency=11.72ms context=527 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\02-langgraph-persistence.md :: LangGraph Persistence：Checkpoint、Thread 与 Store > 3. Checkpointer
- `cross-neg-005` answerable=False latency=11.34ms context=488 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `cross-neg-006` answerable=False latency=10.33ms context=464 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\15-short-long-memory.md :: LangGraph Short-term 与 Long-term Memory > 参考资料
- `cross-neg-007` answerable=False latency=11.67ms context=635 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\01-rag-overview.md :: Retrieval-Augmented Generation（RAG）概述 > 2. RAG 的两个阶段 > 在线查询阶段
- `cross-neg-008` answerable=False latency=13.20ms context=550 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `cross-neg-009` answerable=False latency=10.73ms context=485 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\21-retrieval-routing.md :: Retrieval Routing 检索路由 > 实现要点与工程实践
- `cross-neg-010` answerable=False latency=11.67ms context=481 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\06-postgres-index.md :: PostgreSQL 索引与查询计划 > 核心概念
- `cross-neg-011` answerable=False latency=11.84ms context=456 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\01-prompt-injection-and-tool-security.md :: Agent Prompt Injection 与 Tool 安全 > 3. Tool 安全原则 > 审计与脱敏
- `cross-neg-012` answerable=False latency=12.42ms context=544 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\11-guardrails.md :: Agent Guardrails 输入输出护栏 > 实现要点与工程实践
- `cross-neg-013` answerable=False latency=11.65ms context=528 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\22-query-decomposition.md :: Query Decomposition 查询分解 > 建议验证
- `cross-neg-014` answerable=False latency=11.32ms context=583 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `cross-neg-015` answerable=False latency=11.59ms context=457 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 建议验证
- `cross-neg-016` answerable=False latency=12.21ms context=556 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `cross-neg-017` answerable=False latency=11.91ms context=480 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\12-segment.md :: Milvus Segment 与查询执行 > 实现要点与工程实践
- `cross-neg-018` answerable=False latency=11.26ms context=566 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\13-scalar-index.md :: Milvus Scalar Index 标量索引 > 核心概念
- `cross-neg-019` answerable=False latency=12.05ms context=638 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 4. HNSW
- `cross-neg-020` answerable=False latency=12.22ms context=473 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 1. 为什么需要索引
- `cross-neg-021` answerable=False latency=11.96ms context=597 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 2. Bi-Encoder 与 Cross-Encoder > Bi-Encoder
- `cross-neg-022` answerable=False latency=11.83ms context=661 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `cross-neg-023` answerable=False latency=11.34ms context=464 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\09-graph-rag.md :: GraphRAG 知识图谱增强检索 > 实现要点与工程实践
- `cross-neg-024` answerable=False latency=12.23ms context=549 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\01-langchain-agent-tools.md :: LangChain Agent、create_agent 与 Tool > 6. Streaming
- `cross-neg-025` answerable=False latency=12.34ms context=575 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\03-retriever-interface.md :: LangChain Retriever 抽象 > 实现要点与工程实践
- `cross-neg-026` answerable=False latency=11.98ms context=517 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `cross-neg-027` answerable=False latency=11.76ms context=522 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\02-fastapi-lifecycle.md :: FastAPI Lifespan 与资源生命周期 > 实现要点与工程实践
- `cross-neg-028` answerable=False latency=12.29ms context=539 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\07-docker-networking.md :: Docker 网络与容器通信 > 与 RAG Knowledge Agent 的联系

### hierarchical_hybrid

- `k8s-pod-001` answerable=True latency=26.96ms context=721 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-002` answerable=True latency=29.55ms context=683 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-pod-003` answerable=True latency=28.14ms context=749 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-004` answerable=True latency=32.51ms context=725 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-001` answerable=True latency=27.64ms context=806 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-002` answerable=True latency=36.18ms context=799 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-003` answerable=True latency=33.38ms context=702 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-004` answerable=True latency=36.22ms context=756 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-001` answerable=True latency=29.57ms context=669 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-002` answerable=True latency=31.30ms context=745 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-003` answerable=True latency=41.27ms context=630 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-004` answerable=True latency=29.87ms context=666 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-001` answerable=True latency=33.49ms context=668 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-002` answerable=True latency=28.81ms context=703 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-003` answerable=True latency=27.32ms context=627 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-004` answerable=True latency=35.29ms context=672 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的限制与注意事项
- `k8s-pod-005` answerable=True latency=30.31ms context=711 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-006` answerable=True latency=27.30ms context=820 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-007` answerable=True latency=29.79ms context=691 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-008` answerable=True latency=31.75ms context=696 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `k8s-svc-005` answerable=True latency=28.42ms context=725 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-006` answerable=True latency=33.00ms context=800 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-007` answerable=True latency=35.95ms context=642 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-008` answerable=True latency=34.80ms context=783 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-005` answerable=True latency=33.56ms context=688 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-006` answerable=True latency=33.17ms context=741 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-007` answerable=True latency=33.93ms context=729 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-008` answerable=True latency=30.87ms context=662 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-005` answerable=True latency=30.24ms context=706 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-006` answerable=True latency=34.05ms context=672 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-007` answerable=True latency=40.11ms context=595 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-008` answerable=True latency=27.93ms context=643 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-001` answerable=False latency=32.28ms context=535 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 建议验证
- `k8s-neg-002` answerable=False latency=39.44ms context=561 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-003` answerable=False latency=26.55ms context=858 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\00-kubernetes-comprehensive-guide.md :: Kubernetes 深度技术手册：工作负载、网络、存储与生产运维 > 4. Service 与集群网络
- `k8s-neg-004` answerable=False latency=33.40ms context=604 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-005` answerable=False latency=25.49ms context=692 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-006` answerable=False latency=32.56ms context=687 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-neg-007` answerable=False latency=44.50ms context=668 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\07-docker-networking.md :: Docker 网络与容器通信 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-008` answerable=False latency=33.47ms context=603 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-009` answerable=False latency=30.21ms context=725 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\00-kubernetes-comprehensive-guide.md :: Kubernetes 深度技术手册：工作负载、网络、存储与生产运维 > 4. Service 与集群网络
- `k8s-neg-010` answerable=False latency=35.18ms context=695 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-neg-011` answerable=False latency=28.59ms context=430 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\05-redis-cache.md :: Redis 缓存基础 > 核心概念
- `k8s-neg-012` answerable=False latency=37.60ms context=656 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\06-postgres-index.md :: PostgreSQL 索引与查询计划 > 实现要点与工程实践
- `k8s-neg-013` answerable=False latency=40.96ms context=726 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\00-kubernetes-comprehensive-guide.md :: Kubernetes 深度技术手册：工作负载、网络、存储与生产运维 > 9. HPA 与资源管理
- `k8s-neg-014` answerable=False latency=33.44ms context=743 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\00-kubernetes-comprehensive-guide.md :: Kubernetes 深度技术手册：工作负载、网络、存储与生产运维 > 7. Storage：PV、PVC 与 StorageClass
- `k8s-neg-015` answerable=False latency=43.29ms context=512 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\06-sentence-window.md :: Sentence Window Retrieval 句子窗口检索 > 实现要点与工程实践
- `k8s-neg-016` answerable=False latency=35.02ms context=780 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 3. RRF 公式
- `k8s-neg-017` answerable=False latency=29.78ms context=1166 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 4. 向量索引：FLAT、IVF 与 HNSW
- `k8s-neg-018` answerable=False latency=40.52ms context=508 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `k8s-neg-019` answerable=False latency=31.59ms context=759 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-020` answerable=False latency=32.15ms context=707 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 实现要点与工程实践
- `cross-milvus-001` answerable=True latency=29.69ms context=753 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-schema-design.md :: Milvus Schema 设计 > 核心概念
- `cross-milvus-002` answerable=True latency=35.91ms context=659 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 1. 设计目标
- `cross-milvus-003` answerable=True latency=28.56ms context=723 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 1. 设计目标
- `cross-milvus-004` answerable=True latency=27.96ms context=799 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 1. 设计目标
- `cross-milvus-005` answerable=True latency=33.44ms context=812 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\milvus\02-bm25-full-text-search.md :: Milvus Full Text Search 与 BM25 Function > 6. 常见问题排查
- `cross-milvus-006` answerable=True latency=36.83ms context=517 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\04-insert-upsert-delete.md :: Milvus Insert、Upsert 与 Delete > 核心概念
- `cross-milvus-007` answerable=True latency=36.99ms context=758 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\rag\00-rag-comprehensive-guide.md :: RAG 深度工程手册：从数据摄取到可评估的知识问答系统 > 2. 数据摄取：原始文件不等于可检索知识
- `cross-milvus-008` answerable=True latency=37.21ms context=491 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\05-consistency-level.md :: Milvus Consistency Level 一致性级别 > 核心概念
- `cross-milvus-009` answerable=True latency=30.58ms context=851 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\14-filtered-search.md :: Milvus Filtered Search 过滤向量检索 > 核心概念
- `cross-milvus-010` answerable=True latency=34.38ms context=444 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\14-filtered-search.md :: Milvus Filtered Search 过滤向量检索 > 实现要点与工程实践
- `cross-milvus-011` answerable=True latency=28.38ms context=1198 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 4. 向量索引：FLAT、IVF 与 HNSW
- `cross-milvus-012` answerable=True latency=31.80ms context=1209 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 4. 向量索引：FLAT、IVF 与 HNSW
- `cross-milvus-013` answerable=True latency=37.17ms context=1265 tokens returned=5 merged_parent=2 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 4. 向量索引：FLAT、IVF 与 HNSW
- `cross-milvus-014` answerable=True latency=31.20ms context=1076 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 2. Collection、Schema 与实体模型
- `cross-milvus-015` answerable=True latency=35.73ms context=968 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 5. 写入路径与 Segment 生命周期
- `cross-rag-001` answerable=True latency=35.79ms context=820 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 1. 为什么需要 Chunk
- `cross-rag-002` answerable=True latency=39.69ms context=762 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 2. 常见切分策略 > Markdown 标题感知切分
- `cross-rag-003` answerable=True latency=33.26ms context=648 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\02-document-chunking.md :: RAG 文档解析与 Chunking > 2. 常见切分策略 > Recursive Character Splitting
- `cross-rag-004` answerable=True latency=38.75ms context=858 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\rag\00-rag-comprehensive-guide.md :: RAG 深度工程手册：从数据摄取到可评估的知识问答系统 > 3. Chunking：为什么切块策略决定检索上限
- `cross-rag-005` answerable=True latency=28.31ms context=1284 tokens returned=5 merged_parent=2 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 9. Parent–Child 检索与 Auto-merging
- `cross-rag-006` answerable=True latency=33.67ms context=714 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\rag\00-rag-comprehensive-guide.md :: RAG 深度工程手册：从数据摄取到可评估的知识问答系统 > 4. Embedding 与 Dense Retrieval
- `cross-rag-007` answerable=True latency=30.44ms context=937 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\rag\00-rag-comprehensive-guide.md :: RAG 深度工程手册：从数据摄取到可评估的知识问答系统 > 4. Embedding 与 Dense Retrieval
- `cross-rag-008` answerable=True latency=35.52ms context=665 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\03-dense-retrieval-embeddings.md :: Dense Retrieval 与 Embedding > 3. Dense Retrieval 的优势和局限
- `cross-rag-009` answerable=True latency=32.52ms context=1033 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 2. BM25 的组成
- `cross-rag-010` answerable=True latency=38.40ms context=596 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 3. 倒排索引
- `cross-rag-011` answerable=True latency=36.71ms context=644 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\04-bm25-sparse-retrieval.md :: BM25 与 Sparse Retrieval > 4. Analyzer 的作用
- `cross-rag-012` answerable=True latency=29.37ms context=1008 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 3. Dense Vector、Sparse Vector 与相似度度量
- `cross-rag-013` answerable=True latency=26.83ms context=1003 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 1. 为什么需要 Hybrid Retrieval
- `cross-rag-014` answerable=True latency=31.99ms context=803 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 5. 候选数量与最终 Top-K
- `cross-rag-015` answerable=True latency=36.09ms context=996 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\rag\05-hybrid-search-rrf.md :: Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF） > 1. 为什么需要 Hybrid Retrieval
- `cross-rag-016` answerable=True latency=34.00ms context=718 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 2. Bi-Encoder 与 Cross-Encoder > Cross-Encoder
- `cross-rag-017` answerable=True latency=30.78ms context=589 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 4. Context Builder
- `cross-rag-018` answerable=True latency=38.98ms context=804 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 2. Recall@K
- `cross-rag-019` answerable=True latency=32.38ms context=943 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 3. Dense Vector、Sparse Vector 与相似度度量
- `cross-rag-020` answerable=True latency=32.04ms context=524 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 1. 为什么需要离线评估
- `cross-rag-021` answerable=True latency=34.40ms context=735 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\12-agentic-rag.md :: Agentic RAG 智能体检索 > 核心概念
- `cross-rag-022` answerable=True latency=36.70ms context=694 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\12-agentic-rag.md :: Agentic RAG 智能体检索 > 实现要点与工程实践
- `cross-agent-001` answerable=True latency=34.77ms context=666 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\00-agent-engineering-comprehensive-guide.md :: Agent 工程深度手册：工具调用、控制流、状态管理与 Harness > 2. ReAct：Reasoning 与 Acting 的循环
- `cross-agent-002` answerable=True latency=30.12ms context=552 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\02-react-pattern.md :: ReAct Agent 推理与行动模式 > 实现要点与工程实践
- `cross-agent-003` answerable=True latency=29.81ms context=539 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\03-function-calling.md :: LLM Function Calling 工具调用 > 实现要点与工程实践
- `cross-agent-004` answerable=True latency=30.42ms context=836 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\01-langchain-agent-tools.md :: LangChain Agent、create_agent 与 Tool > 2. Agent Loop
- `cross-agent-005` answerable=True latency=34.20ms context=551 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\07-parallel-agents.md :: Parallel Agent 并行执行 > 实现要点与工程实践
- `cross-agent-006` answerable=True latency=33.03ms context=481 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\10-tool-retry.md :: Agent Tool Retry 与幂等性 > 核心概念
- `cross-agent-007` answerable=True latency=28.81ms context=460 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\10-tool-retry.md :: Agent Tool Retry 与幂等性 > 实现要点与工程实践
- `cross-agent-008` answerable=True latency=30.48ms context=575 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\01-prompt-injection-and-tool-security.md :: Agent Prompt Injection 与 Tool 安全 > 3. Tool 安全原则 > 最小权限
- `cross-lc-001` answerable=True latency=30.46ms context=566 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\00-langchain-deep-dive.md :: LangChain 与 LangGraph 深度工程指南 > 3. Runnable 与 LCEL
- `cross-lc-002` answerable=True latency=39.09ms context=511 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\03-retriever-interface.md :: LangChain Retriever 抽象 > 实现要点与工程实践
- `cross-lc-003` answerable=True latency=26.10ms context=510 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\00-langchain-deep-dive.md :: LangChain 与 LangGraph 深度工程指南 > 6. VectorStore 抽象与后端适配
- `cross-lc-004` answerable=True latency=37.80ms context=465 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\08-vectorstore-abstraction.md :: LangChain Vector Store 抽象 > 实现要点与工程实践
- `cross-lc-005` answerable=True latency=37.78ms context=506 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\11-structured-output.md :: LangChain Structured Output 结构化输出 > 核心概念
- `cross-lc-006` answerable=True latency=32.12ms context=430 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\09-tool-schema.md :: Agent Tool Schema 设计 > 实现要点与工程实践
- `cross-lc-007` answerable=True latency=36.74ms context=635 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\02-lcel.md :: LangChain Expression Language（LCEL） > 实现要点与工程实践
- `cross-lc-008` answerable=True latency=32.24ms context=500 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\04-document-object.md :: LangChain Document 数据结构 > 核心概念
- `cross-infra-001` answerable=True latency=36.43ms context=545 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `cross-infra-002` answerable=True latency=37.57ms context=672 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `cross-infra-003` answerable=True latency=36.79ms context=455 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 核心概念
- `cross-infra-004` answerable=True latency=37.77ms context=542 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 实现要点与工程实践
- `cross-infra-005` answerable=True latency=29.84ms context=732 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 实现要点与工程实践
- `cross-infra-006` answerable=True latency=36.73ms context=619 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 实现要点与工程实践
- `cross-infra-007` answerable=True latency=38.50ms context=499 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 核心概念
- `cross-infra-008` answerable=True latency=34.53ms context=513 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\13-timeouts.md :: Timeout 超时设计 > 实现要点与工程实践
- `cross-infra-009` answerable=True latency=31.95ms context=667 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\02-fastapi-lifecycle.md :: FastAPI Lifespan 与资源生命周期 > 核心概念
- `cross-infra-010` answerable=True latency=34.14ms context=587 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\01-http-api.md :: HTTP API 基础与 REST 设计 > 核心概念
- `cross-neg-001` answerable=False latency=33.24ms context=476 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\08-shards.md :: Milvus Shards 分片 > 核心概念
- `cross-neg-002` answerable=False latency=36.82ms context=667 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\07-partitions.md :: Milvus Partitions 分区 > 实现要点与工程实践
- `cross-neg-003` answerable=False latency=35.01ms context=534 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\00-ai-service-infrastructure-guide.md :: AI 应用后端基础设施深度指南 > 4. Redis 与缓存设计
- `cross-neg-004` answerable=False latency=35.11ms context=527 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\02-langgraph-persistence.md :: LangGraph Persistence：Checkpoint、Thread 与 Store > 3. Checkpointer
- `cross-neg-005` answerable=False latency=38.59ms context=715 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\00-ai-service-infrastructure-guide.md :: AI 应用后端基础设施深度指南 > 3. Asyncio 与线程池
- `cross-neg-006` answerable=False latency=36.57ms context=556 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\15-short-long-memory.md :: LangGraph Short-term 与 Long-term Memory > 参考资料
- `cross-neg-007` answerable=False latency=44.29ms context=596 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\07-retrieval-evaluation.md :: RAG Retrieval Evaluation 指标 > 5. NDCG@K
- `cross-neg-008` answerable=False latency=32.92ms context=650 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\23-hybrid-tuning.md :: Hybrid Retrieval 参数调优 > 实现要点与工程实践
- `cross-neg-009` answerable=False latency=40.62ms context=535 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\21-retrieval-routing.md :: Retrieval Routing 检索路由 > 实现要点与工程实践
- `cross-neg-010` answerable=False latency=42.49ms context=894 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\00-milvus-comprehensive-guide.md :: Milvus 深度技术手册：从向量数据模型到生产级检索系统 > 9. Parent–Child 检索与 Auto-merging
- `cross-neg-011` answerable=False latency=30.19ms context=456 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\01-prompt-injection-and-tool-security.md :: Agent Prompt Injection 与 Tool 安全 > 3. Tool 安全原则 > 审计与脱敏
- `cross-neg-012` answerable=False latency=36.38ms context=544 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\agent\01-prompt-injection-and-tool-security.md :: Agent Prompt Injection 与 Tool 安全 > 2. RAG 中的间接 Prompt Injection
- `cross-neg-013` answerable=False latency=41.99ms context=466 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\22-query-decomposition.md :: Query Decomposition 查询分解 > 建议验证
- `cross-neg-014` answerable=False latency=35.37ms context=583 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `cross-neg-015` answerable=False latency=30.97ms context=706 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\00-kubernetes-comprehensive-guide.md :: Kubernetes 深度技术手册：工作负载、网络、存储与生产运维 > 10. RBAC 与安全
- `cross-neg-016` answerable=False latency=28.95ms context=685 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `cross-neg-017` answerable=False latency=38.51ms context=620 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\12-segment.md :: Milvus Segment 与查询执行 > 实现要点与工程实践
- `cross-neg-018` answerable=False latency=26.94ms context=604 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\13-scalar-index.md :: Milvus Scalar Index 标量索引 > 核心概念
- `cross-neg-019` answerable=False latency=31.25ms context=639 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 4. HNSW
- `cross-neg-020` answerable=False latency=37.83ms context=473 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 1. 为什么需要索引
- `cross-neg-021` answerable=False latency=36.09ms context=597 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\06-reranking-and-context.md :: Reranking 与 RAG Context 构建 > 2. Bi-Encoder 与 Cross-Encoder > Bi-Encoder
- `cross-neg-022` answerable=False latency=34.79ms context=716 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `cross-neg-023` answerable=False latency=36.01ms context=494 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\09-graph-rag.md :: GraphRAG 知识图谱增强检索 > 实现要点与工程实践
- `cross-neg-024` answerable=False latency=32.17ms context=702 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\langchain\00-langchain-deep-dive.md :: LangChain 与 LangGraph 深度工程指南 > 8. LangGraph State 与 Persistence
- `cross-neg-025` answerable=False latency=30.49ms context=601 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\rag\11-sql-rag.md :: Text-to-SQL 与 SQL RAG > 核心概念
- `cross-neg-026` answerable=False latency=33.47ms context=517 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `cross-neg-027` answerable=False latency=31.27ms context=685 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\02-fastapi-lifecycle.md :: FastAPI Lifespan 与资源生命周期 > 实现要点与工程实践
- `cross-neg-028` answerable=False latency=34.01ms context=539 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 实现要点与工程实践
