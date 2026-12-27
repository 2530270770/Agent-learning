# RRF vs Cross-Encoder Reranker

- Dataset: `eval\datasets\rag_qa.jsonl` (52 queries)
- Model: `BAAI/bge-reranker-v2-m3`
- Candidate multiplier: 3

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| rrf | 1 | 0.1389 | 0.1389 | 0.1389 | 0.1389 | 71.58 | 85.98 |
| rrf | 3 | 0.0463 | 0.1389 | 0.1389 | 0.1389 | 71.58 | 85.98 |
| rrf | 5 | 0.0500 | 0.2500 | 0.1639 | 0.1843 | 71.58 | 85.98 |
| reranked | 1 | 0.2778 | 0.2778 | 0.2778 | 0.2778 | 1281.66 | 1475.80 |
| reranked | 3 | 0.1667 | 0.5000 | 0.3750 | 0.4071 | 1281.66 | 1475.80 |
| reranked | 5 | 0.1056 | 0.5278 | 0.3819 | 0.4190 | 1281.66 | 1475.80 |

## Delta (reranked - RRF)

{
  "1": {
    "precision": 0.1388888888888889,
    "recall": 0.1388888888888889,
    "mrr": 0.1388888888888889,
    "ndcg": 0.1388888888888889
  },
  "3": {
    "precision": 0.12037037037037036,
    "recall": 0.3611111111111111,
    "mrr": 0.2361111111111111,
    "ndcg": 0.26818468799603573
  },
  "5": {
    "precision": 0.055555555555555566,
    "recall": 0.2777777777777778,
    "mrr": 0.21805555555555553,
    "ndcg": 0.23472962764763367
  }
}

> Retrieval latency includes Dense, BM25, RRF and Cross-Encoder scoring; it excludes LLM generation. All dataset queries are pre-warmed in both paths.
> The first warm-up request is excluded. Metrics are macro-averaged over answerable queries only.
> This script records the measured result; it does not assume reranking improves every dataset.