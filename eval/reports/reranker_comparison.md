# RRF vs Cross-Encoder Reranker

- Dataset: `eval\datasets\rag_qa_expanded.jsonl` (143 queries)
- Model: `BAAI/bge-reranker-v2-m3`
- Candidate multiplier: 3

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| rrf | 1 | 0.5053 | 0.5000 | 0.5053 | 0.5053 | 82.89 | 112.97 |
| rrf | 3 | 0.2807 | 0.8316 | 0.6456 | 0.6932 | 82.89 | 112.97 |
| rrf | 5 | 0.1937 | 0.9579 | 0.6751 | 0.7458 | 82.89 | 112.97 |
| reranked | 1 | 0.7368 | 0.7316 | 0.7368 | 0.7368 | 760.19 | 1924.51 |
| reranked | 3 | 0.3088 | 0.9158 | 0.8228 | 0.8470 | 760.19 | 1924.51 |
| reranked | 5 | 0.1937 | 0.9579 | 0.8328 | 0.8647 | 760.19 | 1924.51 |

## Delta (reranked - RRF)

{
  "1": {
    "precision": 0.231578947368421,
    "recall": 0.2315789473684211,
    "mrr": 0.231578947368421,
    "ndcg": 0.231578947368421
  },
  "3": {
    "precision": 0.028070175438596467,
    "recall": 0.0842105263157894,
    "mrr": 0.17719298245614035,
    "ndcg": 0.15376011304511183
  },
  "5": {
    "precision": 0.0,
    "recall": 0.0,
    "mrr": 0.15771929824561381,
    "ndcg": 0.11887652133910565
  }
}

> Retrieval latency includes Dense, BM25, RRF and Cross-Encoder scoring; it excludes LLM generation. All dataset queries are pre-warmed in both paths.
> The first warm-up request is excluded. Metrics are macro-averaged over answerable queries only.
> This script records the measured result; it does not assume reranking improves every dataset.