# Hybrid Retrieval Benchmark 与 Query Embedding LRU Cache

## 本次实现范围

本阶段将两个优化点拆开评估，避免把候选池大小和 Query Embedding Cache 的收益混在一起：

1. Candidate Multiplier Benchmark：固定 Dataset / Corpus，比较不同候选池大小的检索质量、延迟和候选量。
2. Query Embedding Cache 独立实验：分别测量纯 Query 向量化和完整 Hybrid Retrieval 在 Cache Off、Cache On Cold、Cache On Warm 下的耗时。

## 1. Candidate Multiplier Benchmark

运行：

~~~powershell
uv run python -m scripts.benchmark_hybrid_candidates --multipliers 1 2 3 --top-k 1 3 5 --repeats 3
~~~

默认 Dataset：eval/datasets/rag_qa_expanded.jsonl，Corpus：data/raw/knowledge。

输出：

- eval/reports/hybrid_candidate_benchmark.json
- eval/reports/hybrid_candidate_benchmark.md

### 候选池统计

Hybrid 每个分支的请求候选数：

~~~text
candidate_k = final_top_k * candidate_multiplier
~~~

Benchmark 新增以下实际统计（取自 RetrievalTrace.parameters）：

- dense_candidate_count：Dense Retriever 返回给融合层的候选数。
- sparse_candidate_count：Sparse BM25 Retriever 返回给融合层的候选数。
- unique_candidate_count：RRF 按 chunk_id 去重后的候选并集大小，发生最终 Top-K 截断之前。
- overlap_count：两路命中的重叠数，计算为 Dense 数 + Sparse 数 - Unique Union。
- mean_overlap_ratio：重叠数除以两路候选数之和，再对 Query 求平均。

这些是 Retriever 实际交给融合层的候选数量，不等同于 Milvus 内部扫描的向量数量。它们能回答：增大 multiplier 是否确实扩大了候选并集，以及两路检索有多少重复命中。

### 延迟采样

- 默认每条 Query 测量 3 轮，使用所有轮次的延迟样本计算 P50/P95。
- Quality 指标只使用最后一轮，避免把重复的同一批标注 Query 当成独立样本。
- 每个 multiplier 测量前清空并预热该 Dataset 的 Query Embedding Cache，因此这里对比的是 warm-cache 稳态延迟。
- Retriever 的一次 warm-up 请求不计入延迟样本。
- Cache Off / Cold / Warm 的独立性能对比由下一节脚本负责。

参数建议：

- Recall@K / MRR 上升且 P95 增幅可接受：较大的候选池可能值得保留。
- Recall/MRR 基本不变但延迟上升：考虑减小 multiplier。
- 同时观察 Unique Union 和 Overlap：如果两路候选大量重叠，继续增大候选池可能收益有限。

## 2. Query Embedding LRU Cache

实现位置：

- app/knowledge/query_embedding_cache.py：线程安全、有界 LRU 容器。
- app/knowledge/embeddings.py：EmbeddingModel.encode_query() 命中缓存时返回向量副本。
- app/config.py：缓存开关和容量配置。
- app/rag/factory.py：在 Dense Retriever 初始化时注入配置。

缓存 Key 是原始 Query 字符串，Value 是归一化后的 Query Embedding（float32）。缓存只位于 Dense Embedding 层，不缓存 RetrievalResult，因此不会跳过 Milvus 查询、metadata filters、Top-K 或索引更新。

默认配置：

~~~env
QUERY_EMBEDDING_CACHE_ENABLED=true
QUERY_EMBEDDING_CACHE_SIZE=512
~~~

禁用：

~~~env
QUERY_EMBEDDING_CACHE_ENABLED=false
# 或
QUERY_EMBEDDING_CACHE_SIZE=0
~~~

查看运行时统计：

~~~python
embedding_model.query_cache_info()
embedding_model.clear_query_cache()
~~~

### 独立性能实验

入口：

~~~powershell
uv run python -m scripts.benchmark_query_embedding_cache --repeats 3
~~~

可选参数：

~~~powershell
uv run python -m scripts.benchmark_query_embedding_cache --dataset eval/datasets/rag_qa_expanded.jsonl --repeats 5 --cache-size 512
~~~

输出：

- eval/reports/query_embedding_cache_benchmark.json
- eval/reports/query_embedding_cache_benchmark.md

实验分成两层：

**A. Embedding-only**

只调用 EmbeddingModel.encode_query()，不访问 Milvus。用来测量 SentenceTransformer 向量化和 Cache 查找/复制本身的开销。

**B. End-to-end Hybrid Retrieval**

调用 HybridRetriever.retrieve()，包含 Dense Query Embedding、Dense Milvus Search、Sparse BM25 Search 和 RRF。它回答 Cache 对整个检索请求的真实影响，而不是只看向量化速度。

每层都比较三种状态：

| 状态 | 设置 | 测量方式 |
|---|---|---|
| Cache Off | 容量 0 | 对相同 Query 序列重复测量 |
| Cache On Cold | 空缓存、正常容量 | 清空后测量第一轮 |
| Cache On Warm | 正常容量 | 先在计时区间外预加载所有唯一 Query，再测量重复轮次 |

模型和 Milvus 的一次预热在计时前完成，避免把首次模型初始化或客户端启动混入 Cache 收益。报告会保存 Query 总数、唯一 Query 数、重复数、Cache hits/misses/evictions，以及 P50/P95。

注意：Cold 测量是一轮 Query 序列。如果 Dataset 内部存在重复 Query，重复项仍可能命中缓存；Warm 阶段只有在 Cache 容量足以容纳所有唯一 Query、且没有 eviction 时，才是真正全热命中。

### 如何解释实验结果

- Embedding-only Warm P50 大幅下降：Cache 确实减少了重复 Query 的模型推理。
- Hybrid Warm P50 下降较少：说明端到端耗时中，Milvus Dense/Sparse Search 等其他阶段占比更高。
- Embedding-only 变快但 Hybrid 几乎不变：Cache 有效，但不是当前完整检索链路的主要瓶颈。
- Cache Off 的 Cache 计数为 0 是预期行为：容量为 0 时不存储，也不维护 hit/miss 统计。
- 不要只看 hit rate；要结合 embedding-only 和 end-to-end 的 P50/P95 判断真实收益。

## 3. 通用 Hybrid Evaluation 统计完善

入口：

~~~powershell
uv run python -m scripts.evaluate_hybrid_retrieval --modes dense sparse hybrid --repeats 3
~~~

新增内容：

- --repeats：每条 Query 重复测量轮数，默认 3。
- 延迟分布汇总所有轮次的样本。
- Quality 指标使用最后一轮结果。
- Hybrid 结果增加 Dense、Sparse、Unique Union、Overlap 的 mean/min/max 统计。
- 每条 Query 记录候选数和该 Query 多轮延迟中位数。

## 4. 测试与验证命令

~~~powershell
uv run pytest -q tests/test_query_embedding_cache.py
uv run pytest -q tests/test_hybrid_retriever.py tests/test_evaluate_hybrid_retrieval.py
uv run pytest -q
~~~

实验命令：

~~~powershell
uv run python -m scripts.benchmark_query_embedding_cache --repeats 3
uv run python -m scripts.benchmark_hybrid_candidates --multipliers 1 2 3 --top-k 1 3 5 --repeats 3
~~~

## 5. 设计边界

- LRU 元数据与缓存读写由锁保护；模型推理不持有缓存锁。
- 并发请求同一个未缓存 Query 时可能重复计算，但不会为避免重复计算而串行化所有模型推理。
- 超过容量时淘汰最近最少使用的条目；命中时返回 NumPy 副本。
- 缓存是进程内缓存，多 Worker 进程各自维护独立缓存。
- Cache 只减少 Query Embedding 的重复计算，不会减少 Milvus 查询，也不缓存检索结果。
- 所有性能结果依赖硬件、模型版本、Milvus 负载、Dataset 和 Corpus；必须保留报告中的指纹与环境信息，不把单次结果泛化。
