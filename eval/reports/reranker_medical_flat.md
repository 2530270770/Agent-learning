# RRF vs Cross-Encoder Reranker

- Dataset: `eval\datasets\rag_qa.jsonl` (52 queries)
- Model: `BAAI/bge-reranker-v2-m3`
- Candidate multiplier: 3

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| rrf | 1 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 15.49 | 19.08 |
| rrf | 3 | 0.2870 | 0.8611 | 0.6620 | 0.7133 | 15.49 | 19.08 |
| rrf | 5 | 0.1833 | 0.9167 | 0.6731 | 0.7348 | 15.49 | 19.08 |
| reranked | 1 | 0.5556 | 0.5556 | 0.5556 | 0.5556 | 949.66 | 1110.00 |
| reranked | 3 | 0.3148 | 0.9444 | 0.7269 | 0.7827 | 949.66 | 1110.00 |
| reranked | 5 | 0.1944 | 0.9722 | 0.7338 | 0.7947 | 949.66 | 1110.00 |

## Delta (reranked - RRF)

{
  "1": {
    "precision": 0.05555555555555558,
    "recall": 0.05555555555555558,
    "mrr": 0.05555555555555558,
    "ndcg": 0.05555555555555558
  },
  "3": {
    "precision": 0.02777777777777779,
    "recall": 0.08333333333333326,
    "mrr": 0.06481481481481488,
    "ndcg": 0.06944444444444442
  },
  "5": {
    "precision": 0.0111111111111111,
    "recall": 0.05555555555555558,
    "mrr": 0.06064814814814812,
    "ndcg": 0.05991585954456424
  }
}

> Retrieval latency includes Dense, BM25, RRF and Cross-Encoder scoring; it excludes LLM generation. All dataset queries are pre-warmed in both paths.
> The first warm-up request is excluded. Metrics are macro-averaged over answerable queries only.
> This script records the measured result; it does not assume reranking improves every dataset.