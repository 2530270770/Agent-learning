# Hybrid Candidate Multiplier Benchmark

- Dataset: eval\datasets\rag_qa_expanded.jsonl (143 queries; SHA256 4877bb52f371d94ab80da2a92f50f10ef594638c895326ed9f7d5ab08196b996)
- Corpus: 111 files; SHA256 c309d3484ea46e381387ee7d1ad17f44a25bc7c6cf72828f0e8b9e7bd2b07852
- Top-K: [1, 3, 5]; RRF k: 60; repeats: 3
- Baseline: multiplier 2
- Cache is cleared and all dataset queries are preloaded before each multiplier; measured latency is steady-state warm-cache latency.

## Quality, latency and candidate pool

| Multiplier | K | Precision@K | Recall@K | MRR | P50 ms | P95 ms | Dense n | Sparse n | Unique union | Overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.7579 | 0.7526 | 0.7579 | 7.32 | 9.73 | 5.00 | 5.00 | 8.06 | 1.94 |
| 1 | 3 | 0.3158 | 0.9368 | 0.8368 | 7.32 | 9.73 | 5.00 | 5.00 | 8.06 | 1.94 |
| 1 | 5 | 0.1916 | 0.9474 | 0.8389 | 7.32 | 9.73 | 5.00 | 5.00 | 8.06 | 1.94 |
| 2 | 1 | 0.7684 | 0.7632 | 0.7684 | 7.02 | 8.60 | 10.00 | 10.00 | 16.37 | 3.63 |
| 2 | 3 | 0.3158 | 0.9368 | 0.8404 | 7.02 | 8.60 | 10.00 | 10.00 | 16.37 | 3.63 |
| 2 | 5 | 0.1937 | 0.9579 | 0.8446 | 7.02 | 8.60 | 10.00 | 10.00 | 16.37 | 3.63 |
| 3 | 1 | 0.7789 | 0.7737 | 0.7789 | 7.70 | 9.25 | 15.00 | 15.00 | 24.92 | 5.08 |
| 3 | 3 | 0.3193 | 0.9474 | 0.8509 | 7.70 | 9.25 | 15.00 | 15.00 | 24.92 | 5.08 |
| 3 | 5 | 0.1937 | 0.9579 | 0.8530 | 7.70 | 9.25 | 15.00 | 15.00 | 24.92 | 5.08 |

## Delta versus baseline

| Multiplier | K | Recall delta | MRR delta | P50 delta ms | P95 delta ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | -0.0105 | -0.0105 | +0.30 | +1.13 |
| 1 | 3 | +0.0000 | -0.0035 | +0.30 | +1.13 |
| 1 | 5 | -0.0105 | -0.0056 | +0.30 | +1.13 |
| 2 | 1 | +0.0000 | +0.0000 | +0.00 | +0.00 |
| 2 | 3 | +0.0000 | +0.0000 | +0.00 | +0.00 |
| 2 | 5 | +0.0000 | +0.0000 | +0.00 | +0.00 |
| 3 | 1 | +0.0105 | +0.0105 | +0.68 | +0.65 |
| 3 | 3 | +0.0105 | +0.0105 | +0.68 | +0.65 |
| 3 | 5 | +0.0000 | +0.0084 | +0.68 | +0.65 |

## Interpretation

- candidate_k = top_k * candidate_multiplier for each branch.
- Dense/Sparse counts are the actual returned branch candidates; Unique union is after chunk_id deduplication and before final Top-K clipping.
- Overlap = Dense count + Sparse count - Unique union.
- Latency percentiles pool all measured query-round samples; quality metrics use the final round only.
- Compare Recall/MRR with P50/P95 and candidate volume together.
- Conclusions apply only to the recorded dataset and corpus fingerprints.
