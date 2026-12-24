# Hybrid Retrieval Evaluation

- Dataset: `eval/datasets/rag_qa.jsonl` (SHA256 `29c6cce4f92ae9485a7cfe2d9c5231fe4218827c0f58d38f13bc52a896fb86b9`)
- Queries: 52 (positive 32 / negative 20)
- Corpus: `data/raw/knowledge` (111 files; SHA256 `c309d3484ea46e381387ee7d1ad17f44a25bc7c6cf72828f0e8b9e7bd2b07852`)
- Dense backend: `milvus`
- Dense collection: `knowledge_chunks`
- Sparse collection: `knowledge_chunks_sparse`
- Embedding: `BAAI/bge-small-zh-v1.5` (512 dims)
- Top-K: `[1, 3, 5]`

## Retrieval quality and latency

| Mode | K | Precision@K | Precision@Returned | Recall@K | MRR | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 1 | 0.8750 | 0.8750 | 0.8594 | 0.8750 | 17.78 | 20.94 |
| dense | 3 | 0.3438 | 0.3438 | 1.0000 | 0.9375 | 17.78 | 20.94 |
| dense | 5 | 0.2063 | 0.2063 | 1.0000 | 0.9375 | 17.78 | 20.94 |
| sparse | 1 | 0.8125 | 0.8125 | 0.7969 | 0.8125 | 5.03 | 7.32 |
| sparse | 3 | 0.3438 | 0.3438 | 1.0000 | 0.9062 | 5.03 | 7.32 |
| sparse | 5 | 0.2063 | 0.2063 | 1.0000 | 0.9062 | 5.03 | 7.32 |
| hybrid | 1 | 0.9062 | 0.9062 | 0.8906 | 0.9062 | 27.30 | 30.35 |
| hybrid | 3 | 0.3438 | 0.3438 | 1.0000 | 0.9531 | 27.30 | 30.35 |
| hybrid | 5 | 0.2063 | 0.2063 | 1.0000 | 0.9531 | 27.30 | 30.35 |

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
    "dense",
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

### dense

- `k8s-pod-001` answerable=True latency=25.02ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-002` answerable=True latency=20.32ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-pod-003` answerable=True latency=21.24ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-004` answerable=True latency=20.69ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-001` answerable=True latency=19.05ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-002` answerable=True latency=20.28ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-003` answerable=True latency=19.82ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-004` answerable=True latency=18.82ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-001` answerable=True latency=18.76ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-002` answerable=True latency=18.14ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-003` answerable=True latency=17.79ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-004` answerable=True latency=18.45ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-001` answerable=True latency=17.96ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-002` answerable=True latency=17.43ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-003` answerable=True latency=16.90ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-004` answerable=True latency=17.92ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的限制与注意事项
- `k8s-pod-005` answerable=True latency=16.13ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-006` answerable=True latency=17.16ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-007` answerable=True latency=18.69ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-008` answerable=True latency=18.01ms top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `k8s-svc-005` answerable=True latency=16.39ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-006` answerable=True latency=16.69ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-007` answerable=True latency=16.46ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-008` answerable=True latency=18.63ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-005` answerable=True latency=17.87ms top1=data\raw\knowledge\infra\08-compose-healthcheck.md :: Docker Compose Healthcheck 与依赖 > 实现要点与工程实践
- `k8s-vol-006` answerable=True latency=17.20ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-007` answerable=True latency=25.03ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-008` answerable=True latency=16.66ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-005` answerable=True latency=15.94ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-006` answerable=True latency=16.75ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-007` answerable=True latency=17.12ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-008` answerable=True latency=17.22ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-001` answerable=False latency=17.05ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 建议验证
- `k8s-neg-002` answerable=False latency=17.83ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-003` answerable=False latency=17.77ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-neg-004` answerable=False latency=17.24ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-005` answerable=False latency=16.64ms top1=data\raw\knowledge\kubernetes\06-probes.md :: Kubernetes Liveness、Readiness 与 Startup Probe > 核心概念
- `k8s-neg-006` answerable=False latency=17.32ms top1=data\raw\knowledge\langchain\09-callbacks.md :: LangChain Callbacks 回调机制 > 核心概念
- `k8s-neg-007` answerable=False latency=17.90ms top1=data\raw\knowledge\rag\16-retrieval-cache.md :: Retrieval Cache 检索缓存 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-008` answerable=False latency=18.31ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-009` answerable=False latency=17.15ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-neg-010` answerable=False latency=18.15ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-011` answerable=False latency=17.30ms top1=data\raw\knowledge\infra\05-redis-cache.md :: Redis 缓存基础 > 核心概念
- `k8s-neg-012` answerable=False latency=18.09ms top1=data\raw\knowledge\infra\06-postgres-index.md :: PostgreSQL 索引与查询计划 > 实现要点与工程实践
- `k8s-neg-013` answerable=False latency=17.68ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-014` answerable=False latency=17.44ms top1=data\raw\knowledge\infra\07-docker-networking.md :: Docker 网络与容器通信 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-015` answerable=False latency=17.67ms top1=data\raw\knowledge\infra\04-threadpool.md :: ThreadPoolExecutor 线程池 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-016` answerable=False latency=17.74ms top1=data\raw\knowledge\rag\02-multi-query.md :: Multi-Query Retrieval 多查询检索 > 参考资料
- `k8s-neg-017` answerable=False latency=17.32ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `k8s-neg-018` answerable=False latency=16.79ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `k8s-neg-019` answerable=False latency=19.23ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-020` answerable=False latency=17.97ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 实现要点与工程实践

### sparse

- `k8s-pod-001` answerable=True latency=5.06ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-002` answerable=True latency=8.76ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-003` answerable=True latency=7.62ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-004` answerable=True latency=8.14ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-001` answerable=True latency=6.32ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-002` answerable=True latency=6.23ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-003` answerable=True latency=5.12ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-004` answerable=True latency=4.55ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-001` answerable=True latency=6.31ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-002` answerable=True latency=7.07ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-003` answerable=True latency=4.90ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-004` answerable=True latency=4.59ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-001` answerable=True latency=5.62ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-002` answerable=True latency=5.62ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-003` answerable=True latency=5.98ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-004` answerable=True latency=5.66ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的限制与注意事项
- `k8s-pod-005` answerable=True latency=4.66ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-006` answerable=True latency=5.32ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-007` answerable=True latency=4.53ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-pod-008` answerable=True latency=4.41ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-005` answerable=True latency=4.61ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-006` answerable=True latency=5.00ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-007` answerable=True latency=4.77ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-008` answerable=True latency=4.55ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-005` answerable=True latency=4.79ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-006` answerable=True latency=3.96ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-007` answerable=True latency=5.62ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-008` answerable=True latency=4.70ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-cm-005` answerable=True latency=4.32ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-006` answerable=True latency=3.90ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-007` answerable=True latency=5.79ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-008` answerable=True latency=4.66ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-001` answerable=False latency=5.66ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 核心概念
- `k8s-neg-002` answerable=False latency=5.24ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 核心概念
- `k8s-neg-003` answerable=False latency=5.92ms top1=data\raw\knowledge\rag\22-query-decomposition.md :: Query Decomposition 查询分解 > 实现要点与工程实践
- `k8s-neg-004` answerable=False latency=4.79ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-005` answerable=False latency=4.78ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-006` answerable=False latency=5.64ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-neg-007` answerable=False latency=5.20ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-neg-008` answerable=False latency=4.91ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-009` answerable=False latency=4.39ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 核心概念
- `k8s-neg-010` answerable=False latency=5.72ms top1=data\raw\knowledge\kubernetes\06-probes.md :: Kubernetes Liveness、Readiness 与 Startup Probe > 核心概念
- `k8s-neg-011` answerable=False latency=4.90ms top1=data\raw\knowledge\langchain\02-langgraph-persistence.md :: LangGraph Persistence：Checkpoint、Thread 与 Store > 1. 为什么 Agent 需要持久化
- `k8s-neg-012` answerable=False latency=5.64ms top1=data\raw\knowledge\milvus\19-aliases.md :: Milvus Collection Alias 集合别名 > 实现要点与工程实践
- `k8s-neg-013` answerable=False latency=4.64ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `k8s-neg-014` answerable=False latency=5.24ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-neg-015` answerable=False latency=4.49ms top1=data\raw\knowledge\infra\14-rate-limiting.md :: Rate Limiting 限流 > 核心概念
- `k8s-neg-016` answerable=False latency=4.87ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-neg-017` answerable=False latency=5.49ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `k8s-neg-018` answerable=False latency=5.05ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `k8s-neg-019` answerable=False latency=4.29ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-020` answerable=False latency=4.39ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 核心概念

### hybrid

- `k8s-pod-001` answerable=True latency=25.21ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-002` answerable=True latency=28.74ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-pod-003` answerable=True latency=27.51ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-004` answerable=True latency=31.27ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > 工作负载控制器
- `k8s-svc-001` answerable=True latency=28.29ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 解决什么问题
- `k8s-svc-002` answerable=True latency=28.43ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-003` answerable=True latency=26.12ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-004` answerable=True latency=28.77ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-001` answerable=True latency=27.99ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-002` answerable=True latency=28.13ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-003` answerable=True latency=27.18ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-004` answerable=True latency=28.54ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-001` answerable=True latency=29.61ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 是什么
- `k8s-cm-002` answerable=True latency=28.20ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-003` answerable=True latency=27.07ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-004` answerable=True latency=28.93ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的限制与注意事项
- `k8s-pod-005` answerable=True latency=26.34ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-006` answerable=True latency=27.27ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 是什么
- `k8s-pod-007` answerable=True latency=27.44ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-pod-008` answerable=True latency=27.11ms top1=data\raw\knowledge\kubernetes\05-deployments-rollouts.md :: Kubernetes Deployment 与滚动更新 > 核心概念
- `k8s-svc-005` answerable=True latency=27.83ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-006` answerable=True latency=27.91ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 如何选择后端 Pod
- `k8s-svc-007` answerable=True latency=26.00ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > Service 的端口字段
- `k8s-svc-008` answerable=True latency=26.91ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-vol-005` answerable=True latency=26.52ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 的作用
- `k8s-vol-006` answerable=True latency=27.36ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-vol-007` answerable=True latency=26.35ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > PersistentVolume 与 PersistentVolumeClaim
- `k8s-vol-008` answerable=True latency=28.13ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > Volume 与 volumeMounts 的关系
- `k8s-cm-005` answerable=True latency=27.16ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-006` answerable=True latency=27.17ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-cm-007` answerable=True latency=27.31ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 与容器镜像解耦
- `k8s-cm-008` answerable=True latency=27.04ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-001` answerable=False latency=26.72ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 建议验证
- `k8s-neg-002` answerable=False latency=26.93ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-003` answerable=False latency=31.97ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的网络与存储共享
- `k8s-neg-004` answerable=False latency=27.72ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-005` answerable=False latency=26.95ms top1=data\raw\knowledge\kubernetes\04-configmaps.md :: Kubernetes ConfigMap 配置管理 > ConfigMap 的数据如何注入 Pod
- `k8s-neg-006` answerable=False latency=26.92ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-neg-007` answerable=False latency=26.55ms top1=data\raw\knowledge\rag\16-retrieval-cache.md :: Retrieval Cache 检索缓存 > 与 RAG Knowledge Agent 的联系
- `k8s-neg-008` answerable=False latency=27.30ms top1=data\raw\knowledge\kubernetes\09-rbac.md :: Kubernetes RBAC 权限控制 > 核心概念
- `k8s-neg-009` answerable=False latency=26.86ms top1=data\raw\knowledge\kubernetes\02-services-networking.md :: Kubernetes Service 与服务发现 > 常见 Service 类型
- `k8s-neg-010` answerable=False latency=28.00ms top1=data\raw\knowledge\kubernetes\01-pods-and-workloads.md :: Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性
- `k8s-neg-011` answerable=False latency=28.64ms top1=data\raw\knowledge\infra\05-redis-cache.md :: Redis 缓存基础 > 核心概念
- `k8s-neg-012` answerable=False latency=32.08ms top1=data\raw\knowledge\infra\06-postgres-index.md :: PostgreSQL 索引与查询计划 > 实现要点与工程实践
- `k8s-neg-013` answerable=False latency=29.09ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 实现要点与工程实践
- `k8s-neg-014` answerable=False latency=26.98ms top1=data\raw\knowledge\kubernetes\03-storage-volumes.md :: Kubernetes Volume 与持久化存储 > emptyDir 临时卷
- `k8s-neg-015` answerable=False latency=27.69ms top1=data\raw\knowledge\rag\06-sentence-window.md :: Sentence Window Retrieval 句子窗口检索 > 实现要点与工程实践
- `k8s-neg-016` answerable=False latency=27.19ms top1=data\raw\knowledge\rag\02-multi-query.md :: Multi-Query Retrieval 多查询检索 > 参考资料
- `k8s-neg-017` answerable=False latency=27.06ms top1=data\raw\knowledge\milvus\01-vector-indexes.md :: Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW > 3. IVF_FLAT
- `k8s-neg-018` answerable=False latency=28.92ms top1=data\raw\knowledge\infra\03-asyncio.md :: Python asyncio 事件循环 > 核心概念
- `k8s-neg-019` answerable=False latency=27.18ms top1=data\raw\knowledge\kubernetes\07-hpa-autoscaling.md :: Kubernetes Horizontal Pod Autoscaler > 实现要点与工程实践
- `k8s-neg-020` answerable=False latency=26.69ms top1=data\raw\knowledge\kubernetes\08-ingress.md :: Kubernetes Ingress 流量入口 > 实现要点与工程实践
