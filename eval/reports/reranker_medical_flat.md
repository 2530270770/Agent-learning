# RRF vs Cross-Encoder Reranker

- Dataset: `eval\datasets\rag_qa.jsonl` (52 queries)
- Model: `BAAI/bge-reranker-v2-m3`
- Candidate multiplier: 3

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| rrf | 1 | 0.6389 | 0.6389 | 0.6389 | 0.6389 | 13.52 | 18.84 |
| rrf | 3 | 0.3333 | 1.0000 | 0.8148 | 0.8631 | 13.52 | 18.84 |
| rrf | 5 | 0.2000 | 1.0000 | 0.8148 | 0.8631 | 13.52 | 18.84 |
| reranked | 1 | 0.8056 | 0.8056 | 0.8056 | 0.8056 | 444.80 | 508.11 |
| reranked | 3 | 0.3056 | 0.9167 | 0.8565 | 0.8720 | 444.80 | 508.11 |
| reranked | 5 | 0.2000 | 1.0000 | 0.8773 | 0.9079 | 444.80 | 508.11 |

## Delta (reranked - RRF)

{
  "1": {
    "precision": 0.16666666666666674,
    "recall": 0.16666666666666674,
    "mrr": 0.16666666666666674,
    "ndcg": 0.16666666666666674
  },
  "3": {
    "precision": -0.027777777777777735,
    "recall": -0.08333333333333337,
    "mrr": 0.04166666666666663,
    "ndcg": 0.008934228273802303
  },
  "5": {
    "precision": 0.0,
    "recall": 0.0,
    "mrr": 0.0625,
    "ndcg": 0.04482394144658519
  }
}

> Retrieval latency includes Dense, BM25, RRF and Cross-Encoder scoring; it excludes LLM generation. All dataset queries are pre-warmed in both paths.
> The first warm-up request is excluded. Metrics are macro-averaged over answerable queries only.
> This script records the measured result; it does not assume reranking improves every dataset.