# Hybrid Retrieval Evaluation

- Dataset: `eval/datasets/rag_qa.jsonl` (SHA256 `29c6cce4f92ae9485a7cfe2d9c5231fe4218827c0f58d38f13bc52a896fb86b9`)
- Queries: 52 (positive 32 / negative 20)
- Corpus: `data/raw/knowledge` (111 files; SHA256 `c309d3484ea46e381387ee7d1ad17f44a25bc7c6cf72828f0e8b9e7bd2b07852`)
- Dense backend: `milvus`
- Dense collection: `knowledge_chunks`
- Sparse collection: `knowledge_chunks_sparse`
- Embedding: `BAAI/bge-small-zh-v1.5` (512 dims)
- Top-K: `[1, 3, 5]`; repeats: `3`

## Retrieval quality and latency

| Mode | K | Precision@K | Precision@Returned | Recall@K | MRR | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 1 | 0.8750 | 0.8750 | 0.8594 | 0.8750 | 4.22 | 19.32 |
| dense | 3 | 0.3438 | 0.3438 | 1.0000 | 0.9375 | 4.22 | 19.32 |
| dense | 5 | 0.2063 | 0.2063 | 1.0000 | 0.9375 | 4.22 | 19.32 |
| sparse | 1 | 0.8125 | 0.8125 | 0.7969 | 0.8125 | 4.48 | 5.24 |
| sparse | 3 | 0.3438 | 0.3438 | 1.0000 | 0.9062 | 4.48 | 5.24 |
| sparse | 5 | 0.2063 | 0.2063 | 1.0000 | 0.9062 | 4.48 | 5.24 |
| hybrid | 1 | 0.9062 | 0.9062 | 0.8906 | 0.9062 | 7.03 | 8.14 |
| hybrid | 3 | 0.3438 | 0.3438 | 1.0000 | 0.9531 | 7.03 | 8.14 |
| hybrid | 5 | 0.2063 | 0.2063 | 1.0000 | 0.9531 | 7.03 | 8.14 |

## Hybrid candidate-pool statistics

| Metric | Mean | Min | Max |
|---|---:|---:|---:|
| Dense candidates | 10.00 | 10 | 10 |
| Sparse candidates | 10.00 | 10 | 10 |
| Unique RRF union | 15.90 | 12 | 20 |
| Dense/Sparse overlap | 4.10 | 0 | 8 |
| Mean overlap ratio | 0.2048 | - | - |

## Hybrid vs Dense

| K | Metric | Dense | Hybrid | Absolute delta | Relative change |
|---:|---|---:|---:|---:|---:|
| 1 | precision | 0.8750 | 0.9062 | +0.0312 | +3.57% |
| 1 | precision_returned | 0.8750 | 0.9062 | +0.0312 | +3.57% |
| 1 | recall | 0.8594 | 0.8906 | +0.0312 | +3.64% |
| 1 | mrr | 0.8750 | 0.9062 | +0.0312 | +3.57% |
| 3 | precision | 0.3438 | 0.3438 | +0.0000 | +0.00% |
| 3 | precision_returned | 0.3438 | 0.3438 | +0.0000 | +0.00% |
| 3 | recall | 1.0000 | 1.0000 | +0.0000 | +0.00% |
| 3 | mrr | 0.9375 | 0.9531 | +0.0156 | +1.67% |
| 5 | precision | 0.2063 | 0.2063 | +0.0000 | +0.00% |
| 5 | precision_returned | 0.2063 | 0.2063 | +0.0000 | +0.00% |
| 5 | recall | 1.0000 | 1.0000 | +0.0000 | +0.00% |
| 5 | mrr | 0.9375 | 0.9531 | +0.0156 | +1.67% |

## Interpretation and limitations

- Dense and BM25 candidate counts are the post-retriever, pre-RRF candidate counts; unique count is the deduplicated union before final Top-K clipping.
- Overlap count = Dense count + Sparse count - unique union count. Overlap ratio divides this by the sum of both branch counts.
- Latency includes retrieval calls (embedding, Milvus query and RRF), excludes LLM generation and the single warm-up call. P50/P95 pool all measured query-round samples.
- Quality metrics use the final measured round; repeated rounds are for latency stability, not extra independent labeled samples.
- No shared min_score is applied: dense and BM25 score scales differ. RRF is rank-derived, not a probability.
- This ranking-only experiment does not report FPR; calibrate an abstention threshold on a validation set before reporting FPR.
- Dataset and corpus fingerprints are recorded. Conclusions apply only to the recorded corpus and labeled query set.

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
    "dense",
    "sparse",
    "hybrid"
  ],
  "min_score": null,
  "hybrid_candidate_multiplier": 2,
  "hybrid_rrf_k": 60,
  "warmup_per_mode": 1,
  "repeats": 3
}
```

## Per-query evidence

### dense

- `k8s-pod-001` answerable=True median_latency=4.02ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-002` answerable=True median_latency=3.93ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-pod-003` answerable=True median_latency=4.17ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-004` answerable=True median_latency=4.91ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-001` answerable=True median_latency=4.30ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-002` answerable=True median_latency=4.29ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-003` answerable=True median_latency=4.10ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-004` answerable=True median_latency=4.22ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-001` answerable=True median_latency=4.06ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-002` answerable=True median_latency=4.32ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-003` answerable=True median_latency=4.20ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-004` answerable=True median_latency=4.48ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-001` answerable=True median_latency=4.01ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-002` answerable=True median_latency=4.72ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-003` answerable=True median_latency=3.81ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-004` answerable=True median_latency=4.31ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的限制与注意事项
- `k8s-pod-005` answerable=True median_latency=4.94ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-006` answerable=True median_latency=4.12ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-007` answerable=True median_latency=4.46ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-008` answerable=True median_latency=4.28ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `k8s-svc-005` answerable=True median_latency=4.14ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-006` answerable=True median_latency=3.95ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-007` answerable=True median_latency=4.06ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-008` answerable=True median_latency=4.96ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-005` answerable=True median_latency=4.98ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 实现要点与工程实践
- `k8s-vol-006` answerable=True median_latency=4.26ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-007` answerable=True median_latency=4.14ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-008` answerable=True median_latency=5.05ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-005` answerable=True median_latency=3.90ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-006` answerable=True median_latency=4.50ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-007` answerable=True median_latency=4.03ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-008` answerable=True median_latency=4.36ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-001` answerable=False median_latency=4.76ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 建议验证
- `k8s-neg-002` answerable=False median_latency=4.16ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-003` answerable=False median_latency=4.05ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-neg-004` answerable=False median_latency=4.22ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-005` answerable=False median_latency=3.80ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\06-probes.md :: Kubernetes Liveness、Readiness 与 Startup Probe > 核心概念
- `k8s-neg-006` answerable=False median_latency=4.42ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\langchain\09-callbacks.md :: LangChain Callbacks 回调机制 > 核心概念
- `k8s-neg-007` answerable=False median_latency=4.12ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\rag\16-retrieval-cache.md :: Retrieval Cache 检索缓存 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-008` answerable=False median_latency=3.94ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-009` answerable=False median_latency=4.36ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-neg-010` answerable=False median_latency=4.27ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-011` answerable=False median_latency=4.18ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\infra\05-redis-cache.md :: Redis 缓存基础 > 核心概念
- `k8s-neg-012` answerable=False median_latency=3.52ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\infra\06-postgres-index.md :: PostgreSQL 索引与查询计划 > 实现要点与工程实践
- `k8s-neg-013` answerable=False median_latency=4.17ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-014` answerable=False median_latency=3.93ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\infra\07-docker-networking.md :: Docker 网络与容器通信 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-015` answerable=False median_latency=4.38ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-016` answerable=False median_latency=4.33ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\rag\02-multi-query.md :: Multi-Query Retrieval 多查询检索 > 参考资料
- `k8s-neg-017` answerable=False median_latency=4.14ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `k8s-neg-018` answerable=False median_latency=3.88ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `k8s-neg-019` answerable=False median_latency=4.28ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-020` answerable=False median_latency=3.86ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 实现要点与工程实践

### sparse

- `k8s-pod-001` answerable=True median_latency=4.81ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-002` answerable=True median_latency=5.29ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-003` answerable=True median_latency=4.85ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-004` answerable=True median_latency=5.02ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-001` answerable=True median_latency=4.75ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-002` answerable=True median_latency=4.53ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-003` answerable=True median_latency=4.58ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-004` answerable=True median_latency=4.67ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-001` answerable=True median_latency=4.29ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-002` answerable=True median_latency=4.23ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-003` answerable=True median_latency=3.92ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-004` answerable=True median_latency=4.49ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-001` answerable=True median_latency=4.73ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-002` answerable=True median_latency=4.81ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-003` answerable=True median_latency=4.57ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-004` answerable=True median_latency=4.62ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的限制与注意事项
- `k8s-pod-005` answerable=True median_latency=4.80ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-006` answerable=True median_latency=4.56ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-007` answerable=True median_latency=4.49ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-pod-008` answerable=True median_latency=4.59ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-005` answerable=True median_latency=4.19ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-006` answerable=True median_latency=4.49ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-007` answerable=True median_latency=4.41ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-008` answerable=True median_latency=4.49ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-005` answerable=True median_latency=4.31ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-006` answerable=True median_latency=4.95ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-007` answerable=True median_latency=4.72ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-008` answerable=True median_latency=4.80ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-cm-005` answerable=True median_latency=4.26ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-006` answerable=True median_latency=4.20ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-007` answerable=True median_latency=4.59ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-008` answerable=True median_latency=4.28ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-001` answerable=False median_latency=4.45ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 核心概念
- `k8s-neg-002` answerable=False median_latency=4.35ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 核心概念
- `k8s-neg-003` answerable=False median_latency=4.25ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\rag\22-query-decomposition.md :: Query Decomposition 查询分解 > 实现要点与工程实践
- `k8s-neg-004` answerable=False median_latency=4.29ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-005` answerable=False median_latency=4.37ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-006` answerable=False median_latency=4.63ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-neg-007` answerable=False median_latency=4.59ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-neg-008` answerable=False median_latency=4.52ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-009` answerable=False median_latency=4.38ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 核心概念
- `k8s-neg-010` answerable=False median_latency=4.34ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\06-probes.md :: Kubernetes Liveness、Readiness 与 Startup Probe > 核心概念
- `k8s-neg-011` answerable=False median_latency=4.10ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\langchain\02-langgraph-persistence.md :: LangGraph Persistence：Checkpoint、Thread 与 Store > 1. 为什么 Agent 需要持久化
- `k8s-neg-012` answerable=False median_latency=3.94ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\milvus\19-aliases.md :: Milvus Collection Alias 集合别名 > 实现要点与工程实践
- `k8s-neg-013` answerable=False median_latency=4.16ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `k8s-neg-014` answerable=False median_latency=4.36ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-neg-015` answerable=False median_latency=4.33ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\infra\14-rate-limiting.md :: Rate Limiting 限流 > 核心概念
- `k8s-neg-016` answerable=False median_latency=3.88ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-neg-017` answerable=False median_latency=4.81ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `k8s-neg-018` answerable=False median_latency=4.30ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `k8s-neg-019` answerable=False median_latency=4.25ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-020` answerable=False median_latency=4.09ms dense=0 sparse=0 unique=5 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 核心概念

### hybrid

- `k8s-pod-001` answerable=True median_latency=6.89ms dense=10 sparse=10 unique=13 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-002` answerable=True median_latency=6.86ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-pod-003` answerable=True median_latency=8.34ms dense=10 sparse=10 unique=12 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-004` answerable=True median_latency=7.79ms dense=10 sparse=10 unique=15 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-001` answerable=True median_latency=7.69ms dense=10 sparse=10 unique=14 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-002` answerable=True median_latency=7.02ms dense=10 sparse=10 unique=17 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-003` answerable=True median_latency=7.22ms dense=10 sparse=10 unique=14 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-004` answerable=True median_latency=6.82ms dense=10 sparse=10 unique=18 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-001` answerable=True median_latency=6.95ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-002` answerable=True median_latency=7.02ms dense=10 sparse=10 unique=14 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-003` answerable=True median_latency=7.29ms dense=10 sparse=10 unique=19 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-004` answerable=True median_latency=7.13ms dense=10 sparse=10 unique=12 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-001` answerable=True median_latency=7.53ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-002` answerable=True median_latency=7.36ms dense=10 sparse=10 unique=13 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-003` answerable=True median_latency=7.19ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-004` answerable=True median_latency=6.99ms dense=10 sparse=10 unique=15 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的限制与注意事项
- `k8s-pod-005` answerable=True median_latency=6.81ms dense=10 sparse=10 unique=13 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-006` answerable=True median_latency=6.28ms dense=10 sparse=10 unique=12 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-007` answerable=True median_latency=7.01ms dense=10 sparse=10 unique=15 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-008` answerable=True median_latency=7.22ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `k8s-svc-005` answerable=True median_latency=6.88ms dense=10 sparse=10 unique=15 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-006` answerable=True median_latency=7.56ms dense=10 sparse=10 unique=17 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-007` answerable=True median_latency=7.13ms dense=10 sparse=10 unique=19 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-008` answerable=True median_latency=7.54ms dense=10 sparse=10 unique=15 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-005` answerable=True median_latency=6.95ms dense=10 sparse=10 unique=18 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-006` answerable=True median_latency=7.35ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-007` answerable=True median_latency=6.52ms dense=10 sparse=10 unique=14 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-008` answerable=True median_latency=6.93ms dense=10 sparse=10 unique=14 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-005` answerable=True median_latency=7.17ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-006` answerable=True median_latency=6.68ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-007` answerable=True median_latency=6.70ms dense=10 sparse=10 unique=19 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-008` answerable=True median_latency=7.04ms dense=10 sparse=10 unique=13 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-001` answerable=False median_latency=7.12ms dense=10 sparse=10 unique=13 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 建议验证
- `k8s-neg-002` answerable=False median_latency=7.04ms dense=10 sparse=10 unique=15 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-003` answerable=False median_latency=7.43ms dense=10 sparse=10 unique=18 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-neg-004` answerable=False median_latency=7.42ms dense=10 sparse=10 unique=18 top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-005` answerable=False median_latency=7.60ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-006` answerable=False median_latency=7.03ms dense=10 sparse=10 unique=17 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-neg-007` answerable=False median_latency=6.90ms dense=10 sparse=10 unique=20 top1=data\raw\knowledge\rag\16-retrieval-cache.md :: Retrieval Cache 检索缓存 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-008` answerable=False median_latency=7.06ms dense=10 sparse=10 unique=18 top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-009` answerable=False median_latency=7.37ms dense=10 sparse=10 unique=15 top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-neg-010` answerable=False median_latency=7.35ms dense=10 sparse=10 unique=15 top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-neg-011` answerable=False median_latency=7.55ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\infra\05-redis-cache.md :: Redis 缓存基础 > 核心概念
- `k8s-neg-012` answerable=False median_latency=6.62ms dense=10 sparse=10 unique=20 top1=data\raw\knowledge\infra\06-postgres-index.md :: PostgreSQL 索引与查询计划 > 实现要点与工程实践
- `k8s-neg-013` answerable=False median_latency=6.55ms dense=10 sparse=10 unique=17 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `k8s-neg-014` answerable=False median_latency=6.78ms dense=10 sparse=10 unique=19 top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-neg-015` answerable=False median_latency=6.94ms dense=10 sparse=10 unique=19 top1=data\raw\knowledge\rag\06-sentence-window.md :: Sentence Window Retrieval 句子窗口检索 > 实现要点与工程实践
- `k8s-neg-016` answerable=False median_latency=6.87ms dense=10 sparse=10 unique=20 top1=data\raw\knowledge\rag\02-multi-query.md :: Multi-Query Retrieval 多查询检索 > 参考资料
- `k8s-neg-017` answerable=False median_latency=7.32ms dense=10 sparse=10 unique=14 top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `k8s-neg-018` answerable=False median_latency=6.72ms dense=10 sparse=10 unique=14 top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `k8s-neg-019` answerable=False median_latency=7.29ms dense=10 sparse=10 unique=16 top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-020` answerable=False median_latency=7.02ms dense=10 sparse=10 unique=19 top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 实现要点与工程实践
