# Hierarchical Retriever 与 Auto-merging

## 目标

让 Agent 真正使用独立的分层 Collection。检索只在 L3 Leaf 上执行 Dense + BM25，并通过 RRF 融合；随后从 PostgreSQL ParentStore 获取 L2 Parent，满足覆盖率条件时用 Parent 替代多个命中的 Leaf。

## 在线调用链

1. retrieve_information 显式调用 get_hierarchical_hybrid_retriever，并将检索器注入 RAGService.retrieve_context。
2. RAGService 本身仍默认使用原有 Flat Hybrid，保证已有离线评估和服务调用不被静默切换。
3. HierarchicalHybridRetriever 并发执行 Dense 与 BM25，使用 RRF 排序 L3 候选。
4. 根据 Leaf 的 parent_chunk_id 查询 PostgreSQL ParentStore；Parent 查询按 leaf 上的 tenant/user/owner/knowledge-base/ACL scope 分组。
5. 对每个 L2 Parent 计算 retrieved_leaf_count / leaf_count。达到最少命中子块数且覆盖率达到阈值时，合并为一个 Parent 候选。
6. 未达到阈值时保留原始 Leaf。最终按聚合 RRF 分数排序并截取 top_k。
7. 原有 get_hybrid_retriever 保留扁平检索，用于基线对照；Agent 退出时由 assistant_langchain.py 释放分层 Retriever 的 Milvus / PostgreSQL 资源。

## Auto-merging 参数

- leaf_candidate_multiplier=4：先检索更宽的叶子候选池，再在合并后截取最终 top_k。
- merge_threshold=0.5：同一个 Parent 下命中的 Leaf 至少覆盖其全部 Leaf 的 50%。
- min_children_to_merge=2：至少命中两个不同 Leaf 才执行合并。
- Parent 的 metadata.leaf_count 是建库时实际生成的 L3 数量，不是估算值。

## 为什么需要重新运行一次分层建库

此前 PostgreSQL 中的 L2 Parent 没有 metadata.leaf_count。为避免少量命中被误判为完整上下文，检索器遇到该字段缺失时会安全地保留 Leaf、不做合并。

本次更新 HierarchicalSplitter，在 L2 metadata 中写入 leaf_count。Chunk ID 不变，重新运行分层建库会通过 upsert 更新已有 Parent metadata，并重写相同 L3 IDs，不会清空或覆盖原有扁平 Collection。

## 数据集合

- Dense L3：knowledge_chunks_hierarchical
- Sparse BM25 L3：knowledge_chunks_hierarchical_sparse
- L1/L2：PostgreSQL parent_chunks

Agent 默认切换到上述分层集合。扁平集合保持不变，方便效果对照。

## 当前范围与评估

本阶段实现 L3 → L2 自动合并。L1 Root 仍存储在 ParentStore，暂不自动合并到 L1，避免过早返回整页或过长上下文。

本地验证需覆盖单元测试、真实 Milvus + PostgreSQL 检索和 Agent 工具调用。效果评估比较 Flat Hybrid 与 Hierarchical Hybrid 的 Recall@K、MRR、平均上下文 Token、P50/P95 延迟和 Parent merge rate。
