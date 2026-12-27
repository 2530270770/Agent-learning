# RRF vs Cross-Encoder Reranker

- Dataset: `eval\datasets\rag_qa.jsonl` (52 queries)
- Model: `BAAI/bge-reranker-v2-m3`
- Candidate multiplier: 3

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| rrf | 1 | 0.6389 | 0.6389 | 0.6389 | 0.6389 | 59.39 | 69.96 |
| rrf | 3 | 0.3241 | 0.9722 | 0.7917 | 0.8383 | 59.39 | 69.96 |
| rrf | 5 | 0.2000 | 1.0000 | 0.7986 | 0.8503 | 59.39 | 69.96 |
| reranked | 1 | 0.8056 | 0.8056 | 0.8056 | 0.8056 | 519.19 | 569.20 |
| reranked | 3 | 0.3148 | 0.9444 | 0.8704 | 0.8895 | 519.19 | 569.20 |
| reranked | 5 | 0.2000 | 1.0000 | 0.8843 | 0.9135 | 519.19 | 569.20 |

## Delta (reranked - RRF)

{
  "1": {
    "precision": 0.16666666666666674,
    "recall": 0.16666666666666674,
    "mrr": 0.16666666666666674,
    "ndcg": 0.16666666666666674
  },
  "3": {
    "precision": -0.0092592592592593,
    "recall": -0.02777777777777779,
    "mrr": 0.07870370370370372,
    "ndcg": 0.051259756448408744
  },
  "5": {
    "precision": 0.0,
    "recall": 0.0,
    "mrr": 0.08564814814814803,
    "ndcg": 0.06322299417266974
  }
}

> Retrieval latency includes Dense, BM25, RRF and Cross-Encoder scoring; it excludes LLM generation. All dataset queries are pre-warmed in both paths.
> The first warm-up request is excluded. Metrics are macro-averaged over answerable queries only.
> This script records the measured result; it does not assume reranking improves every dataset.