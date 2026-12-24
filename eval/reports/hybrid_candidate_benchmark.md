# Hybrid Candidate Multiplier Benchmark

- Dataset: eval\datasets\rag_qa_expanded.jsonl (143 queries; SHA256 4877bb52f371d94ab80da2a92f50f10ef594638c895326ed9f7d5ab08196b996)
- Corpus: 111 files; SHA256 c309d3484ea46e381387ee7d1ad17f44a25bc7c6cf72828f0e8b9e7bd2b07852
- Top-K: [1, 3, 5]; RRF k: 60
- Baseline: multiplier 2
- Query embedding cache is warmed before each variant; latency excludes model cold start.

## Quality and latency

| Multiplier | K | Precision@K | Recall@K | MRR | P50 ms | P95 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.7579 | 0.7526 | 0.7579 | 7.14 | 8.12 |
| 1 | 3 | 0.3158 | 0.9368 | 0.8368 | 7.14 | 8.12 |
| 1 | 5 | 0.1916 | 0.9474 | 0.8389 | 7.14 | 8.12 |
| 2 | 1 | 0.7684 | 0.7632 | 0.7684 | 8.31 | 13.07 |
| 2 | 3 | 0.3158 | 0.9368 | 0.8404 | 8.31 | 13.07 |
| 2 | 5 | 0.1937 | 0.9579 | 0.8446 | 8.31 | 13.07 |
| 3 | 1 | 0.7789 | 0.7737 | 0.7789 | 9.37 | 15.12 |
| 3 | 3 | 0.3193 | 0.9474 | 0.8509 | 9.37 | 15.12 |
| 3 | 5 | 0.1937 | 0.9579 | 0.8530 | 9.37 | 15.12 |

## Delta versus baseline

| Multiplier | K | Recall delta | MRR delta | P50 delta ms | P95 delta ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | -0.0105 | -0.0105 | -1.17 | -4.95 |
| 1 | 3 | +0.0000 | -0.0035 | -1.17 | -4.95 |
| 1 | 5 | -0.0105 | -0.0056 | -1.17 | -4.95 |
| 2 | 1 | +0.0000 | +0.0000 | +0.00 | +0.00 |
| 2 | 3 | +0.0000 | +0.0000 | +0.00 | +0.00 |
| 2 | 5 | +0.0000 | +0.0000 | +0.00 | +0.00 |
| 3 | 1 | +0.0105 | +0.0105 | +1.06 | +2.04 |
| 3 | 3 | +0.0105 | +0.0105 | +1.06 | +2.04 |
| 3 | 5 | +0.0000 | +0.0084 | +1.06 | +2.04 |

## Interpretation

- candidate_k = top_k * candidate_multiplier for each branch.
- Dense and BM25 execute concurrently; RRF fuses rankings and returns final Top-K.
- Compare Recall/MRR with P50/P95 together; do not select from latency alone.
- Cache warm-up is repeated for every variant to avoid cold-start bias.
- Conclusions apply only to the recorded dataset and corpus fingerprints.
