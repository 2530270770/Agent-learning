# RAG Retrieval Evaluation Dataset

本目录的 `rag_qa.jsonl` 是一个可人工审阅的中文 Kubernetes 技术检索评估集，包含可回答正样本和不可回答负样本。

## 当前数据规模

- 正样本：32 条，覆盖 Pod、Service、Volume、ConfigMap。
- 负样本：20 条，包含 Kubernetes 邻近主题困难负样本，以及知识库主题范围之外的问题。
- 总计：52 条。

Query 和章节标注由本项目编写，不是 Kubernetes 官方 benchmark。新增样本是用于检索行为诊断的人工构造测试集，仍需要随着真实使用反馈持续复核。

## 数据来源

知识文档位于 `data/raw/knowledge/kubernetes/`，是根据 Kubernetes 官方文档整理的中文学习摘要，每份文档保留官方来源 URL。上游项目：

- https://github.com/kubernetes/website
- https://kubernetes.io/docs/
- 文档许可：Creative Commons Attribution 4.0 International（CC BY 4.0），详见 https://github.com/kubernetes/website/blob/main/LICENSE

## 标注格式

每行一个 JSON object：

- `id`：唯一 ID。
- `query`：检索问题。
- `answerable`：知识库是否包含足够信息回答该问题。
- `relevant_items`：正样本必须非空，记录相关来源和 Markdown 标题路径；负样本必须为空数组。
- `negative_type`：负样本类别，例如 `near_domain`（Kubernetes 邻近主题但文档未覆盖）或 `out_of_domain`（知识库范围之外）。
- `negative_reason`：说明为什么当前知识库不能可靠回答该问题。

正负样本分开计算指标：正样本参与 Precision/Recall/MRR 和 Top-1/Top-K 错误分析；负样本不进入 Recall 分母，而是计算 False Positive Rate（阈值后仍返回结果的负样本比例）和 Abstention Rate（阈值后无结果的比例）。

## 运行

修改知识文档或 chunk 配置后，先重建向量索引：

```bash
uv run python -m scripts.build_knowledge_base_langchain
```

运行阈值扫描：

```bash
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5 --min-scores 0.0 0.2 0.3 0.4 0.5 0.6 0.7
```

报告输出到 `eval/reports/dense_baseline.json` 和 `eval/reports/dense_baseline.md`。JSON 报告会保留正样本的逐条 Top-K 证据，以及负样本的最高原始分数、阈值后是否被错误接受和 Top-K 内容摘要，便于定位失败案例。

## 指标边界

- 指标对 Query 做宏平均。
- 当前正样本 Precision@K 按 source/page/section 去重后的检索单元计算，不是逐 chunk Precision；具体定义见 `eval/retrieval/metrics.py`。
- Recall@K 的分母是人工标注 relevant_items 数量。
- MRR 使用首次命中的排名。
- 正样本 Empty Rate 是阈值后无检索结果的正样本比例。
- 负样本 False Positive Rate 是阈值后至少返回一个结果的负样本比例；Abstention Rate 是其补数。
- 负样本 FPR 不是最终 RAG 的“错误回答率”：生成模型可能拒答，也可能忽略检索结果；本指标只评估检索器是否在无答案问题上仍返回候选。
- IndexFlatIP 返回原始内积分数；Query 与文档向量均 L2 归一化时，内积等于 cosine similarity。
- 阈值不是模型置信度。不能仅凭某个分数将检索结果解释为正确概率。
