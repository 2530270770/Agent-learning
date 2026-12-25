# Reranker 原理与项目实现

## 1. 为什么 RRF 后还需要 Reranker

当前检索链路先由 Dense Retrieval 和 BM25 Sparse Retrieval 并发召回，再使用 RRF 合并排名。RRF 只看两路排名，不理解 Query 与 Chunk 的具体语义关系。

Cross-Encoder Reranker 把 Query 和候选 Chunk 拼成一对输入模型，联合编码后输出相关性分数。它通常比 Bi-Encoder 更擅长精细判断语义关系，但每个 Query-Document Pair 都要单独计算，成本明显高于向量召回。因此工程上先用 Dense / BM25 快速召回较大的候选池，再用 Cross-Encoder 精排。

## 2. Bi-Encoder 与 Cross-Encoder

| 对比 | Bi-Encoder（当前 BGE Embedding） | Cross-Encoder（Reranker） |
|---|---|---|
| 输入 | Query、Document 分别编码 | Query 与 Document 拼成一对 |
| 计算 | 文档向量可离线预计算 | 每次请求对候选重新计算 |
| 检索规模 | 适合百万级向量 ANN 召回 | 适合几十个候选精排 |
| 输出 | 向量相似度 | Query-Document 相关性分数 |
| 优势 | 快、可建立向量索引 | 交互更充分，排序通常更细 |
| 局限 | Query 与 Document 独立编码 | 延迟和算力开销更高 |

Reranker 分数不是概率，不应直接解释为“有 0.9 的概率相关”。

## 3. 本项目的插入位置

Flat 路径：

```text
Dense Retrieval ----+
                    +--> RRF --> 候选池 --> Cross-Encoder Rerank --> Top-K
BM25 Sparse --------+
```

Hierarchical 路径：

```text
Dense L3 + BM25 L3
        |
        v
       RRF
        |
        v
L3 -> L2 Auto-merging
        |
        v
候选池 --> Cross-Encoder Rerank --> Top-K
```

Reranker 放在 Auto-merging 后，可以同时重排 Flat Chunk 和 Hierarchical 最终返回的父 Chunk，不需要把模型逻辑塞进 Milvus 或 ParentStore。

## 4. 代码结构

- `app/rag/reranker.py`
  - `Reranker`：模型无关的 Protocol，输入 Query 和候选列表，返回逐项分数。
  - `CrossEncoderReranker`：Sentence-Transformers CrossEncoder Adapter，模型惰性加载。
  - `RerankingRetriever`：Decorator，扩大候选池、调用 Reranker、排序并裁剪 Top-K。
- `app/rag/contracts.py`
  - `RetrievalCandidate.retrieval_rank` 保存精排前的排名。
  - `rank` 表示当前最终顺序。
  - `dense_rank`、`sparse_rank`、`rrf_score` 原样保留。
  - `rerank_score` 保存 Cross-Encoder 输出。
  - `RetrievalResult.stage_traces` 保存前序 RRF Trace，避免精排覆盖召回阶段的可解释记录。
- `app/rag/factory.py`：统一创建模型和包装 Flat / Hierarchical Retriever。
- `app/agent/tools.py`：Agent 的 `retrieve_information` 使用精排后的 Hierarchical Retriever。
- `app/rag/service.py`：默认 RAGService 使用精排后的 Flat Retriever；可注入原始 Retriever 做基线对照。

## 5. 候选池为什么要扩大

假设用户最终需要 Top-5。若只取 RRF Top-5 再精排，Reranker 只能改变这 5 个候选的顺序，无法把原本排在第 6 名之后但语义更相关的 Chunk 提上来。

本项目默认：

`candidate_k = final_top_k * reranker_candidate_multiplier`

默认 multiplier=3，因此最终 Top-5 会先召回 15 个候选，再精排后返回 5 个。候选池越大，潜在召回越充分，但 Cross-Encoder 延迟也越高；需要通过固定数据集实验确定折中。

## 6. Trace 与分数语义

- `dense_rank`：Dense 分支内的排名。
- `sparse_rank`：BM25 分支内的排名。
- `rrf_score`：RRF 融合分数。
- `retrieval_rank`：Reranker 处理前的候选顺序。
- `rerank_score`：Cross-Encoder 相关性分数。
- `rank`：精排后的最终排名。

`RetrievalResult.stage_traces` 保留 RRF 阶段原始 Trace；当前 `trace` 描述 Reranker 输出。Reranker 失败会向上抛出异常，不会伪装成“没有检索到知识”，也不会静默回退到 RRF。

## 7. 启用配置

```dotenv
RERANKER_ENABLED=true
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RERANKER_CANDIDATE_MULTIPLIER=3
RERANKER_BATCH_SIZE=16
RERANKER_MAX_LENGTH=1024
# 可选：RERANKER_DEVICE=cuda
```

Sentence-Transformers 已是项目依赖，无需再引入一套推理框架。Cross-Encoder 模型在首次精排时惰性加载；首次请求可能需要下载模型，且会有冷启动开销。可以通过 `RERANKER_DEVICE` 指定设备；留空则由 Sentence-Transformers 自动选择。

临时关闭：

```dotenv
RERANKER_ENABLED=false
```

关闭后工厂返回原始 RRF Retriever，便于基线比较。

## 8. 评估

运行：

```powershell
uv run python -m scripts.evaluate_reranker --top-k 1 3 5 --repeats 3
```

默认 `--retrieval-path hierarchical`，与当前 Agent Tool 的实际检索路径一致；该路径需要 Milvus Hierarchical Dense / Sparse Collections 和 PostgreSQL ParentStore。若要单独评估默认 `RAGService` 的 Flat Hybrid，可传 `--retrieval-path flat`，它只依赖 Flat Dense / Sparse Collections。

输出：

- `eval/reports/reranker_comparison.json`
- `eval/reports/reranker_comparison.md`

报告比较 RRF 与 RRF + Cross-Encoder 的 Precision@K、Recall@K、MRR、nDCG@K 和检索 P50/P95 延迟。正样本用于排序指标，负样本保留在逐 Query 记录中。延迟包含 Dense、BM25、RRF 和 Cross-Encoder，不包含 LLM 生成。

必须使用同一数据集、同一候选池倍数、同一 Milvus Collection 和同一模型版本进行对照。Reranker 不保证所有 Query 都变好；如果质量收益不足以抵消延迟，应调低候选池或关闭精排。

## 9. 面试表达

**问：为什么 RRF 后还要 Reranker？**

答：Dense 和 BM25 解决的是高效候选召回，RRF 把两种异构排名融合起来，但 RRF 只使用排名信号，并没有深入建模 Query 与 Chunk 的交互。Cross-Encoder 对 Query-Chunk Pair 联合编码，可以更精细地判断相关性。因此先用 Hybrid Retrieval 召回几十个候选，再用 Reranker 精排，兼顾召回效率和排序质量。

**问：为什么不直接用 Cross-Encoder 检索整个知识库？**

答：Cross-Encoder 需要对每个 Query-Document Pair 单独推理，无法像 Bi-Encoder 那样预计算文档向量并通过 ANN 快速召回。全库逐对计算成本过高，所以它适合重排候选集，而不是替代向量检索。

**问：Reranker 的分数能当概率吗？**

答：不能。它是模型输出的相关性打分，数值尺度依赖模型和任务，不是经过概率校准的置信度。它适合在同一模型、同一请求的候选间排序，不能不经校准就作为跨模型阈值。

**问：如何证明 Reranker 有收益？**

答：在固定 Query Dataset、语料、候选池和模型版本下，对比 RRF 与 RRF+Reranker 的 nDCG、MRR、Recall 和 P50/P95 延迟，并检查逐 Query 排名变化。不能只展示几个效果好的例子。
