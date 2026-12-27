# RRF vs Cross-Encoder Reranker

- Dataset: `eval\datasets\rag_qa.jsonl` (52 queries)
- Model: `BAAI/bge-reranker-v2-m3`
- Candidate multiplier: 3

| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| rrf | 1 | 0.5278 | 0.5278 | 0.5278 | 0.5278 | 14.19 | 23.64 |
| rrf | 3 | 0.2685 | 0.8056 | 0.6528 | 0.6921 | 14.19 | 23.64 |
| rrf | 5 | 0.1778 | 0.8889 | 0.6722 | 0.7268 | 14.19 | 23.64 |
| reranked | 1 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 648.87 | 721.71 |
| reranked | 3 | 0.2593 | 0.7778 | 0.6204 | 0.6607 | 648.87 | 721.71 |
| reranked | 5 | 0.1778 | 0.8889 | 0.6481 | 0.7086 | 648.87 | 721.71 |

## Delta (reranked - RRF)

{
  "1": {
    "precision": -0.02777777777777779,
    "recall": -0.02777777777777779,
    "mrr": -0.02777777777777779,
    "ndcg": -0.02777777777777779
  },
  "3": {
    "precision": -0.009259259259259245,
    "recall": -0.02777777777777779,
    "mrr": -0.03240740740740744,
    "ndcg": -0.031414715376984925
  },
  "5": {
    "precision": 0.0,
    "recall": 0.0,
    "mrr": -0.024074074074074026,
    "ndcg": -0.018234151240533625
  }
}

> Retrieval latency includes Dense, BM25, RRF and Cross-Encoder scoring; it excludes LLM generation. All dataset queries are pre-warmed in both paths.
> The first warm-up request is excluded. Metrics are macro-averaged over answerable queries only.
> This script records the measured result; it does not assume reranking improves every dataset.