# Hybrid Retrieval Evaluation

本实验回答：为什么需要 Hybrid Retrieval？Hybrid + RRF 相比 Dense Retrieval 在当前知识库和测试集上提升多少？

## 对照组

| Mode | 检索路径 | 验证能力 |
|---|---|---|
| Dense | BGE Embedding → Milvus Dense Search | 语义相似、同义改写 |
| Sparse | Milvus BM25 Function → Sparse Search | 类名、函数名、配置键、错误码等精确词项 |
| Hybrid | Dense 与 Sparse 并发 → RRF | 两路互补候选是否改善排序 |

三组使用相同 Dataset、知识库和最终 Top-K。Hybrid 每路候选数由 `HYBRID_CANDIDATE_MULTIPLIER * top_k` 决定，默认 multiplier=2，再 RRF 融合并截取最终 Top-K。

## 运行前提

- `VECTOR_STORE_BACKEND=milvus`
- Milvus 服务已启动。
- Dense Collection 与 BM25 Sparse Collection 均已构建，且来源于同一批知识文件。
- `eval/datasets/rag_qa.jsonl` 的相关章节标注仍对应当前知识文件。

启动 Milvus：

```powershell
docker compose -f docker-compose.milvus.yml up -d
```

知识文件有新增或修改时，先重建 Dense + BM25：

```powershell
uv run python -m scripts.build_knowledge_base_langchain --backend milvus --bm25
```

运行三路对照：

```powershell
uv run python -m scripts.evaluate_hybrid_retrieval
```

只运行 Dense 和 Hybrid：

```powershell
uv run python -m scripts.evaluate_hybrid_retrieval --modes dense hybrid
```

指定 K：

```powershell
uv run python -m scripts.evaluate_hybrid_retrieval --top-k 1 3 5 10
```

比较候选池大小（推荐先比较 1 和 2，观察质量/延迟折中）：

```powershell
uv run python -m scripts.evaluate_hybrid_retrieval --dataset eval/datasets/rag_qa_expanded.jsonl --modes sparse hybrid --hybrid-candidate-multiplier 1 --output eval/reports/hybrid_multiplier1.json --markdown-output eval/reports/hybrid_multiplier1.md
uv run python -m scripts.evaluate_hybrid_retrieval --dataset eval/datasets/rag_qa_expanded.jsonl --modes sparse hybrid --hybrid-candidate-multiplier 2 --output eval/reports/hybrid_multiplier2.json --markdown-output eval/reports/hybrid_multiplier2.md
```

也可在服务运行时通过 `HYBRID_CANDIDATE_MULTIPLIER=1` 降低每路召回数量。该设置会减少 Dense/Sparse 两路返回的候选数和 RRF 输入规模，但可能损失 Recall；不要只看延迟，必须同时比较 Recall@K / MRR。默认仍为 2，避免未经验证就改变线上召回质量。

默认输出：
- `eval/reports/hybrid_retrieval_comparison.json`
- `eval/reports/hybrid_retrieval_comparison.md`

## 指标

- Recall@K：人工标注相关章节在 Top-K 中被找回的比例。
- MRR：第一个相关结果的倒数排名，越高说明相关结果越靠前。
- Precision@K：固定 K 个位置中命中的相关评估单元比例。
- Precision@Returned：实际返回的去重评估单元中的相关比例。
- P50 / P95 latency：检索耗时分位数。
- Hybrid 对 Dense 同时报告绝对变化 `hybrid - dense` 和相对变化 `(hybrid - dense) / dense`。Dense 为 0 时相对变化记为 N/A。

## 重要实验边界

Dense IP/COSINE、BM25 和 RRF 分数不是同一量纲。RRF 分数由排名计算，不是概率。因此本实验不使用同一个 `min_score` 过滤三种模式，而是比较无阈值排序质量。

负样本 Top-1 分数只用于同一模式内部观察分布；不同模式绝对分数不可横向比较。本实验不报告 FPR，因为还没有校准拒答阈值。若要评估拒答能力，应先在验证集上为 Dense、Sparse、Hybrid 分别校准拒答阈值，再在独立测试集报告 FPR / Abstention。

报告记录 Dataset SHA256 和整个知识目录的文件 SHA256，避免数据变化后误把结果当成同一次实验。每个模式先 warm-up 一次，warm-up 不计入延迟。延迟包含检索器调用（Embddino‍Sing、Milvus 查询、RRF），不包含 LLM 生成。

## 如何解释

- Hybrid Recall@K / MRR 高于 Dense：Sparse 提供了 Dense 没有召回或没有排前的相关证据，或 RRF 改善了相关结果排序。
- Sparse 单独表现一般但 Hybrid 提升：BM25 更适合作为补充召回通道，而不是替代 Dense。
- Recall 上升但 Precision 下降：召回更全但噪声也更多，后续可以用 Reranker 控制上下文质量。
- 没有提升：不要为了“用了 Hybrid”宣称收益；查看逐 Query 结果，定位 Analyzer、切词、候选池和标注问题。
- 当前数据集较小时，结论只适用于当前语料和 Query 集；建议补充精确标识符、同义改写、中英混合、拼写变化和不可回答问题。
