# 当前 RAG 流程与项目实现状态

> 更新日期：2026-12-25  
> 分支：`refactor/langchain-clean-architecture`  
> 本文按当前分支代码与 `eval/reports` 中已有实验结果整理。实验数字来自已提交报告，不代表本次重新运行。

## 1. 当前结论

项目已经完成 RAG 核心检索链路：文档加载与分块、Embedding、Milvus Dense、Milvus 原生 BM25、并发 Hybrid Retrieval、RRF、三级 Chunk、PostgreSQL ParentStore、L3→L2 Auto-merging、Cross-Encoder Reranker、Agent Tool 集成和检索评测。

当前 Agent 的实际知识库工具使用 **Hierarchical Hybrid + Reranker**。Flat Hybrid 仍保留为对照路径。已有实验显示 Flat Hybrid 在当前数据集上优于 Hierarchical Hybrid，因此不能把“三级 Chunk”或“更复杂”直接等同于“效果更好”。

阶段 5 的 Reranker 已有实现和对照报告；Evidence Pack 与可靠 Citation 仍是当前 RAG 质量链路最主要的缺口。Redis 两级缓存、完整 LangGraph RAG Workflow、文档版本发布、Agent Runtime 和后端治理属于后续扩展，不应全部作为开始投递实习的前置条件。

## 2. 离线知识库构建流程

```text
data/raw/knowledge/
       |
       v
Document Loader
(TXT / Markdown / PDF / DOCX)
       |
       v
Document / Metadata 规范化
       |
       v
Chunking
  |                         |
  | Flat                    | Hierarchical
  v                         v
Flat Chunks              L1 / L2 / L3
                            |
                 +----------+-----------+
                 |                      |
                 v                      v
          L1 / L2 Parent           L3 Leaf Chunks
          PostgreSQL               Embedding + BM25
                                          |
                                  +-------+-------+
                                  |               |
                                  v               v
                              Dense Vector    Sparse Vector
                                  |               |
                                  v               v
                              Milvus Dense    Milvus BM25
```

关键职责：

- Loader 负责读取不同格式的文件并抽取文本与来源元数据。
- Splitter 负责把文档组织为可检索的 Chunk；HierarchicalSplitter 生成 L1/L2/L3 层级。
- 稳定的 Document / Version / Chunk ID 用于关联来源、父子 Chunk 和重复构建。
- Hierarchical 路径中，L1/L2 Parent 数据保存在 PostgreSQL，L3 Leaf 向量和 Sparse 数据保存在 Milvus。
- Dense Embedding 当前基线为 `BAAI/bge-small-zh-v1.5`，512 维、归一化向量；Dense Metric 使用 IP。归一化后 IP 排序等价于 Cosine 排序。
- BM25 使用 Milvus 原生 Sparse Function / Sparse Search 路径，不与 Dense 原始分数直接相加。

## 3. 在线检索流程

### 3.1 Agent 入口

当前代码调用关系：

```text
scripts/assistant_langchain.py
        |
        v
app/agent/factory.py
  create_assistant_agent()
        |
        v
LangChain create_agent
        |
        v
app/agent/tools.py
  retrieve_information(query)
        |
        v
get_reranked_hierarchical_retriever()
        |
        v
RAGService.retrieve_context()
```

`app/agent/tools.py` 明确调用 `get_reranked_hierarchical_retriever()`。因此当前 Agent Tool 不是只调用 Dense，也不是只调用 Flat Hybrid，而是走下面的分层混合检索与精排链路。

### 3.2 Hierarchical Hybrid + Reranker

```text
                         Query
                           |
                 +---------+---------+
                 |                   |
                 v                   v
           Dense Retrieval      BM25 Retrieval
              (Milvus)             (Milvus)
                 |                   |
                 +---------+---------+
                           |
                           v
                      RRF Fusion
                           |
                           v
                  Hierarchical Candidates
                           |
                           v
                 PostgreSQL ParentStore
                           |
                           v
                    L3 -> L2 Merge
                           |
                           v
                  Candidate Pool Expansion
                           |
                           v
                 Cross-Encoder Reranker
                           |
                           v
                     Final Top-K
                           |
                           v
                    Token Budget
                           |
                           v
                    Agent Context
```

阶段说明：

1. Dense 与 BM25 并发召回 L3 候选。
2. RRF（Reciprocal Rank Fusion）按排名融合两路结果。Dense IP 与 BM25 分数不在同一尺度，不能直接比较原始分数。
3. ParentStore 根据父子关系恢复上层上下文，并执行 L3→L2 Auto-merging。
4. 扩大候选池，为精排保留更多可选 Chunk。Reranker 的候选倍数由配置控制；当前评测使用 multiplier=3。
5. Cross-Encoder 将 Query 与每个候选 Chunk 成对输入模型，输出相关性分数并重新排序。
6. 取最终 Top-K，经过 Token Budget / Context 格式化后交给 Agent。

注意：RRF 分数和 Reranker 分数都不是概率；Reranker 只能重排输入候选，不能找回第一阶段完全没有召回的 Chunk。

## 4. Flat Hybrid 与 Hierarchical Hybrid

项目保留两条路径：

- Flat Hybrid：Flat Dense + BM25 并发召回 → RRF →（可选）Reranker → Top-K。
- Hierarchical Hybrid：L3 Dense + BM25 → RRF → ParentStore → L3→L2 Auto-merging →（可选）Reranker → Top-K。

已提交的 143 Query 对照实验：

| 指标 | Flat Hybrid | Hierarchical Hybrid |
|---|---:|---:|
| Recall@1 | 77.37% | 65.79% |
| Recall@5 | 96.84% | 94.74% |
| MRR@5 | 0.8579 | 0.7798 |
| P50 | 12.22 ms | 34.41 ms |
| 平均 Tokens | 567 | 685 |

当前数据集上 Flat Hybrid 的检索质量和延迟更好。Hierarchical 仍有父子上下文组织方面的工程价值，但目前没有实验依据把它描述为检索质量更优。Agent 当前仍走 Hierarchical 路径；如要改默认路径，应作为独立代码变更并重新验证端到端回答质量。

## 5. Reranker 对照实验

报告：`eval/reports/reranker_comparison.md`  
数据集：143 Queries（95 positive / 48 negative）  
模型：`BAAI/bge-reranker-v2-m3`  
路径：Hierarchical；候选池 multiplier=3；最终 K=1/3/5。

| 指标 | RRF Top-1 | Reranked Top-1 |
|---|---:|---:|
| Precision@1 | 50.53% | 73.68% |
| Recall@1 | 50.00% | 73.16% |
| MRR | 0.5053 | 0.7368 |
| nDCG | 0.5053 | 0.7368 |
| P50 | 82.89 ms | 760.19 ms |
| P95 | 112.97 ms | 1924.51 ms |

结论：

- 精排明显改善当前评测集的 Top-1 排序质量。
- Top-5 Recall 均为 95.79%，说明精排的主要价值是排序，而不是扩大召回边界。
- Reranker 的延迟成本显著：该次实验 P50 从约 83ms 增加到约 760ms，P95 接近 1.93s。
- 因此不能只看质量指标决定默认开启。应根据目标延迟预算、设备、模型加载和批处理方式决定是否启用；后续可测试更小模型、较小候选池、批量推理或设备部署策略。
- 该报告测量检索链路，不包含 LLM 生成时间；结果只代表该数据集、配置和运行环境。

## 6. 已完成的检索评估

主要评估维度：

- Precision@K、Recall@K、MRR。
- nDCG@K（Reranker 对照）。
- P50 / P95 检索延迟。
- Dense / Sparse 候选数量、重合数、RRF 去重候选池大小。
- FAISS 与 Milvus 的检索一致性。
- Flat 与 Hierarchical 路径对照。
- Query Embedding Cache 冷热缓存对照。

已有实验摘要：

- 52 Query 对照集上，Hybrid Recall@1 从 Dense 的 0.8594 提升到 0.8906，MRR@1 从 0.8750 提升到 0.9062。
- FAISS 与 Milvus 在记录的 52 Query Top-5 Chunk ID 重合率为 1.0。
- 143 Query 候选池实验中，candidate multiplier=2 被选为质量、候选规模和延迟之间的折中值。
- Warm Cache 构造场景下，Hybrid Retrieval P50 从 29.282ms 降至 7.238ms，下降约 75.28%。这是检索阶段、重复 Query 的缓存实验，不是 Agent 全链路响应时间下降比例。

不同报告使用的数据集、缓存状态、检索路径和运行环境可能不同，不能把不同实验的 P50 直接横向比较。

## 7. 当前尚未完成的 RAG 工作

### P0：投递前优先完成

1. **Evidence Pack**：把检索结果整理成结构化证据对象，明确 evidence_id、chunk_id、source、section、content、score / rank 等字段。
2. **Citation**：让最终回答中的每个关键事实能映射回 Evidence Pack，来源编号必须真实存在，不能由模型编造。
3. **拒答与证据不足处理**：没有足够证据时明确说明不知道；不能把“检索到了内容”当作“足以回答”。
4. **答案级评测**：至少准备一组问题，检查 Faithfulness / Groundedness、Answer Relevance、Citation Correctness 和无答案问题的拒答行为。
5. **端到端演示与回归**：从启动依赖、构建知识库、启动 Agent 到提问和查看引用，形成可复现步骤。

### P1：有时间再做

- Reranker 延迟优化与开关策略。
- 更系统的 RAG 质量门禁和错误分析。
- Redis Parent Cache / Query Cache 的分布式能力。
- 文档版本、增量索引、原子发布与后台 Worker。
- LangGraph 多阶段 RAG Workflow（Query Rewrite、Evidence Grading、子问题拆分等）。

### P2：不应阻塞第一轮实习投递

- 完整 Agent Runtime、Run / Event Journal、Transactional Outbox。
- Tool Registry、复杂权限体系、HITL 恢复。
- JWT / RBAC / Tenant 隔离等完整多租户后端。
- 前端工作台、Multi-Agent、Skill Registry、Computer Use。

## 8. 面试时如何介绍当前 RAG

可以按下面的顺序讲：

1. 数据离线阶段：多格式文档解析、结构化切块、稳定 Chunk ID。
2. 索引阶段：BGE 生成 Dense 向量，Milvus 保存 Dense；Milvus 原生 BM25 负责 Sparse 检索；PostgreSQL 保存父级 Chunk。
3. 在线召回阶段：Dense 与 BM25 并发检索，RRF 融合排名。
4. 上下文恢复与精排：Hierarchical 路径执行 L3→L2 Auto-merging，再由 Cross-Encoder 精排，最后执行 Token Budget。
5. Agent 集成：LangChain Agent 通过 `retrieve_information` Tool 调用 RAGService。
6. 评估与取舍：通过 Recall、MRR、nDCG 和 P50/P95 对照实验，发现 Flat 在当前数据集上优于 Hierarchical；Reranker 提升 Top-1 质量，但引入明显延迟。

面试表达必须区分“已经实现”“已有实验验证”和“计划实现”，不要把未来路线写成已上线能力。

## 9. 关键代码入口

| 文件 | 职责 |
|---|---|
| `app/agent/factory.py` | 创建 LangChain Agent |
| `app/agent/tools.py` | `retrieve_information` 等 Agent Tools |
| `app/rag/factory.py` | 组装 Flat / Hierarchical / Reranked Retriever |
| `app/rag/hybrid_retriever.py` | Dense + Sparse Hybrid 与 RRF |
| `app/rag/hierarchical_retriever.py` | 分层检索与父子 Chunk 合并 |
| `app/rag/reranker.py` | Reranker Protocol、Cross-Encoder Adapter、重排包装器 |
| `app/rag/service.py` | RAGService 与上下文构建入口 |
| `eval/reports/` | 检索与精排实验报告 |
| `learningnote/Reranker原理与实现.md` | Reranker 原理、实现和评估说明 |
| `进阶流程.md` | 后续 RAG / Agent / 后端治理路线 |

## 10. 投递判断

**现在就可以开始投递 AI 应用 / RAG / Agent / Python 后端相关实习，不需要等完整复刻 SuperMew。**

建议把 Evidence Pack + Citation、拒答与答案级评测、部署演示作为投递期间的最后一轮打磨。Redis、完整 LangGraph Workflow、认证授权和 Multi-Agent 都不是第一轮投递的硬性前置条件。
