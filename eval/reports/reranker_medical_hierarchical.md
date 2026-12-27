# RRF vs Cross-Encoder Reranker

- Dataset: `eval\datasets\rag_qa.jsonl` (52 queries)
- Model: `BAAI/bge-reranker-v2-m3`
- Candidate multiplier: 3

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| rrf | 1 | 0.1944 | 0.1944 | 0.1944 | 0.1944 | 65.58 | 84.83 |
| rrf | 3 | 0.1111 | 0.3333 | 0.2546 | 0.2748 | 65.58 | 84.83 |
| rrf | 5 | 0.1000 | 0.5000 | 0.2949 | 0.3454 | 65.58 | 84.83 |
| reranked | 1 | 0.5278 | 0.5278 | 0.5278 | 0.5278 | 1345.54 | 1528.85 |
| reranked | 3 | 0.2593 | 0.7778 | 0.6343 | 0.6710 | 1345.54 | 1528.85 |
| reranked | 5 | 0.1667 | 0.8333 | 0.6468 | 0.6937 | 1345.54 | 1528.85 |

## Delta (reranked - RRF)

{
  "1": {
    "precision": 0.33333333333333337,
    "recall": 0.33333333333333337,
    "mrr": 0.33333333333333337,
    "ndcg": 0.33333333333333337
  },
  "3": {
    "precision": 0.14814814814814814,
    "recall": 0.4444444444444445,
    "mrr": 0.3796296296296296,
    "ndcg": 0.3961627640873032
  },
  "5": {
    "precision": 0.06666666666666665,
    "recall": 0.33333333333333337,
    "mrr": 0.35185185185185186,
    "ndcg": 0.3483098131902595
  }
}

> Retrieval latency includes Dense, BM25, RRF and Cross-Encoder scoring; it excludes LLM generation. All dataset queries are pre-warmed in both paths.
> The first warm-up request is excluded. Metrics are macro-averaged over answerable queries only.
> This script records the measured result; it does not assume reranking improves every dataset.