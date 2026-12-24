# Hybrid Retrieval Benchmark 与 Query Embedding LRU Cache

## 本次实现范围

本阶段围绕两个目标：

1. 用固定 Dataset 和知识库，对比 Hybrid Retrieval 的 candidate multiplier。
2. 缓存重复 Query 的 Embedding，避免 Dense Retrieval 对相同 Query 重复执行 SentenceTransformer。

## 1. Candidate Multiplier Benchmark

运行入口：

```powershell
uv run python -m scripts.benchmark_hybrid_candidates
```

默认比较 multiplier 1、2、3，Top-K 为 1、3、5，使用：

- Dataset：`eval/datasets/rag_qa_expanded.jsonl`
- Corpus：`data/raw/knowledge`
- Dense：Milvus Dense Search
- Sparse：Milvus BM25
- Fusion：RRF
- RRF k：当前配置 `HYBRID_RRF_K`

也可以指定实验范围：

```powershell
uv run python -m scripts.benchmark_hybrid_candidates --multipliers 1 2 3 --top-k 1 3 5
```

输出：

- `eval/reports/hybrid_candidate_benchmark.json`
- `eval/reports/hybrid_candidate_benchmark.md`

报告记录 Dataset SHA256、知识库文件数量与 SHA256、运行环境、Git commit、每组 Recall/Precision/MRR、P50/P95，以及相对基准 multiplier 的质量和延迟变化。

### 控制变量

Hybrid 每个分支的候选数：

```text
candidate_k = final_top_k * candidate_multiplier
```

Dense 与 Sparse 并发执行，再将两路排名交给 RRF。最终仍只返回 final Top-K。

Benchmark 在每个 multiplier 测量前预热 Dataset 中的 Query Embedding Cache，避免某个 multiplier 因首次模型推理而额外承担冷启动开销。每个模式仍有独立 warm-up 请求，不计入延迟。

### 如何选择参数

不能只根据 P50/P95 选择 multiplier：

- Recall@K / MRR 上升，延迟增幅较小：更大的候选池可能值得保留。
- 延迟明显下降，Recall/MRR 基本不变：较小候选池可能更合适。
- Recall 下降明显：不要为了降低延迟直接缩小候选池。
- 结果只对报告记录的 Dataset 与 Corpus 有效，不应泛化成所有 RAG 数据集的结论。

## 2. Query Embedding LRU Cache

实现位置：

- `app/knowledge/query_embedding_cache.py`：线程安全、有界 LRU 容器。
- `app/knowledge/embeddings.py`：`EmbeddingModel.encode_query()` 命中缓存时直接返回向量副本。
- `app/config.py`：缓存开关和容量配置。
- `app/rag/factory.py`：在 Dense Retriever 初始化时注入配置。

缓存的 Key 是原始 Query 字符串，Value 是归一化后的 Query Embedding（float32）。缓存只位于 Dense Embedding 层，不缓存 RetrievalResult，因此不会绕过 Milvus 查询、metadata filters、Top-K 或实时索引变化。

默认配置：

```env
QUERY_EMBEDDING_CACHE_ENABLED=true
QUERY_EMBEDDING_CACHE_SIZE=512
```

关闭缓存：

```env
QUERY_EMBEDDING_CACHE_ENABLED=false
```

也可以将容量设为 0：

```env
QUERY_EMBEDDING_CACHE_SIZE=0
```

代码中可通过：

```python
embedding_model.query_cache_info()
```

读取 `max_size`、`currsize`、`hits`、`misses`、`evictions`。调用 `clear_query_cache()` 可以清空缓存并重置统计。

### 并发与内存边界

- LRU 元数据与缓存读写由锁保护。
- 模型推理不持有缓存锁，避免长时间阻塞其他 Query。
- 并发请求同一个未缓存 Query 时，可能发生重复计算，但只会保留一个缓存条目；不为避免重复计算而串行化所有模型推理。
- 缓存容量固定上限，超出时淘汰最近最少使用的条目。
- 命中时返回 NumPy 副本，调用方修改返回数组不会污染缓存。
- 缓存是进程内缓存；多 Worker 进程各自维护独立缓存，不是跨进程共享缓存。

## 3. 测试

```powershell
uv run pytest -q tests/test_query_embedding_cache.py
uv run pytest -q tests/test_hybrid_retriever.py tests/test_evaluate_hybrid_retrieval.py
uv run pytest -q
```

## 4. 解释边界

LRU Cache 主要改善重复 Query 的向量化耗时，不会减少首次 Query 的模型推理时间，也不会减少 Dense/Sparse 两路 Milvus Search 的全部耗时。若 Query 几乎不重复，命中率低，缓存收益有限。

Candidate Multiplier Benchmark 用来判断候选池大小与质量/延迟之间的折中；Query Embedding Cache 用来减少重复 Query 的编码开销。两者优化的是不同阶段，应分别观察缓存命中率与检索指标。
