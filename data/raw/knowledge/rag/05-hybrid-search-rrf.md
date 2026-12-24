# Hybrid Retrieval 与 Reciprocal Rank Fusion（RRF）

## 1. 为什么需要 Hybrid Retrieval

Dense Retrieval 擅长语义匹配，BM25 Sparse Retrieval 擅长精确词项匹配。两者关注的信息不同，组合后可以减少单一路径的盲区。

典型流程：

```text
                    Query
                   /     \
          Dense Retrieval  BM25 Retrieval
                |              |
          Dense Candidates  Sparse Candidates
                \              /
                 Deduplicate / Fuse
                         |
                        RRF
                         |
                  Final Top-K Results
  ```

## 2. 为什么不能直接相加原始分数

Dense 的 IP / Cosine 分数与 BM25 分数来自不同计算体系，数值范围和分布不一致。直接相加可能让某一路径因为数值尺度更大而主导结果。

一种解决思路是融合排名，而不是融合原始分数。

## 3. RRF 公式

对于某个候选文档 d：

`RRF(d) = Σ_i 1 / (k + rank_i(d))`

其中：
- i 表示不同检索列表。
- rank_i(d) 是文档在第 i 路检索中的名次。
- k 是平滑常数，常见默认值为 60。
- 某个文档没有出现在某一路结果中，该路不贡献分数。

RRF 分数越高，融合排名越靠前。RRF 不需要 Dense 与 Sparse 原始分数处于同一尺度。

## 4. 去重与身份

融合前后通常要基于稳定的 chunk_id 去重。不能仅根据文本内容去重，因为不同文档可能有相同内容，而同一文档的不同 Chunk 也可能包含相似文本。

如果 Chunk ID 不稳定，文档重建后可能导致去重、评估和引用关系失效。

## 5. 候选数量与最终 Top-K

两路各自召回 candidate_k 个候选，融合去重后再按 RRF 分数排序，最后截取 top_k。两路候选数之和不等于最终返回数；重叠候选会被合并。

candidate_k 越大，越有机会召回相关文档，但会增加融合计算和后续重排成本。需要通过 Recall@K、MRR、延迟等指标调参。

## 6. 并发执行

Dense 和 Sparse 两路通常互相独立，可以并发执行：
1. 提交 Dense 检索任务。
2. 提交 Sparse 检索任务。
3. 等待两路完成。
4. 统一处理异常、超时和取消。
5. 对候选进行去重和 RRF。

并发可以减少两路检索的串行等待时间，但需要注意线程池生命周期、数据库 Client 线程安全性、连接池、超时和异常传播。不要在每次请求中无限创建线程池。

## 7. Hybrid 不保证任何查询都更好

关键词型 Query 可能 BM25 更强，概念型 Query 可能 Dense 更强。应分别评估 Dense-only、Sparse-only 和 Hybrid，而不是预设 Hybrid 一定胜出。

## 参考资料

- Milvus Hybrid Search Retriever：https://milvus.io/docs/milvus_hybrid_search_retriever.md
- Milvus Full Text Search：https://milvus.io/docs/full-text-search.md
