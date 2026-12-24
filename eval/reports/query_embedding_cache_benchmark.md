# Query Embedding Cache Isolated Benchmark

- Dataset: `eval\datasets\rag_qa_expanded.jsonl` (SHA256 `4877bb52f371d94ab80da2a92f50f10ef594638c895326ed9f7d5ab08196b996`)
- Queries: 143; unique: 143; duplicates: 0
- Cache capacity: 512; measured repeats: 3
- Cold = first pass after empty cache; Warm = preload unique queries outside timing, then measure repeated passes.

## Embedding-only latency

| Mode | Samples | Mean ms | P50 ms | P95 ms | Hits | Misses | Evictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| cache_off | 429 | 11.936 | 11.756 | 13.852 | 0 | 0 | 0 |
| cache_on_cold | 143 | 11.512 | 11.585 | 12.543 | 0 | 143 | 0 |
| cache_on_warm | 429 | 0.003 | 0.003 | 0.004 | 429 | 143 | 0 |

## End-to-end Hybrid Retrieval latency

| Mode | Samples | Mean ms | P50 ms | P95 ms | Hits | Misses | Evictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| cache_off | 429 | 30.601 | 29.282 | 37.555 | 0 | 0 | 0 |
| cache_on_cold | 143 | 31.139 | 29.206 | 38.796 | 0 | 143 | 0 |
| cache_on_warm | 429 | 7.445 | 7.238 | 8.932 | 429 | 143 | 0 |

## Interpretation

- Embedding-only warm P50 reduction vs cache-off: 99.97107985551409%.
- Hybrid retrieval warm P50 reduction vs cache-off: 75.28003936237012%.
- Embedding-only measures vectorization plus cache overhead; end-to-end includes Dense/Sparse Milvus work and RRF.
- Cache-off uses capacity 0. Cold and warm phases use the same bounded capacity; warm-up is excluded from timed warm samples.
- If cache capacity is smaller than unique query count, evictions mean warm-cache results are not fully warm.
- Compare P50/P95 and hit/miss/eviction counts; a cache hit does not imply the whole retrieval request is skipped.
- Results are hardware, model, Milvus-load and dataset dependent; repeat on the target machine before drawing a performance conclusion.
