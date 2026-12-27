# RRF vs Cross-Encoder Reranker

- Dataset: `eval\datasets\rag_qa.jsonl` (52 queries)
- Model: `BAAI/bge-reranker-v2-m3`
- Candidate multiplier: 3

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| rrf | 1 | 0.3056 | 0.3056 | 0.3056 | 0.3056 | 73.81 | 87.44 |
| rrf | 3 | 0.2685 | 0.8056 | 0.5093 | 0.5847 | 73.81 | 87.44 |
| rrf | 5 | 0.1889 | 0.9444 | 0.5412 | 0.6420 | 73.81 | 87.44 |
| reranked | 1 | 0.5556 | 0.5556 | 0.5556 | 0.5556 | 1291.53 | 1485.96 |
| reranked | 3 | 0.3056 | 0.9167 | 0.7083 | 0.7616 | 1291.53 | 1485.96 |
| reranked | 5 | 0.1944 | 0.9722 | 0.7208 | 0.7843 | 1291.53 | 1485.96 |

## Delta (reranked - RRF)

{
  "1": {
    "precision": 0.25,
    "recall": 0.25,
    "mrr": 0.25,
    "ndcg": 0.25
  },
  "3": {
    "precision": 0.03703703703703709,
    "recall": 0.11111111111111105,
    "mrr": 0.19907407407407418,
    "ndcg": 0.17691861795634833
  },
  "5": {
    "precision": 0.005555555555555536,
    "recall": 0.02777777777777779,
    "mrr": 0.17962962962962958,
    "ndcg": 0.14224623119575597
  }
}

> Retrieval latency includes Dense, BM25, RRF and Cross-Encoder scoring; it excludes LLM generation. All dataset queries are pre-warmed in both paths.
> The first warm-up request is excluded. Metrics are macro-averaged over answerable queries only.
> This script records the measured result; it does not assume reranking improves every dataset.