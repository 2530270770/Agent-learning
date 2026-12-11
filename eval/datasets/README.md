# RAG Retrieval Evaluation Dataset

本目录的 `rag_qa.jsonl` 是一个可人工审阅的中文 Kubernetes 技术检索评估集。

## 数据来源

知识文档位于 `data/raw/knowledge/kubernetes/`，是根据 Kubernetes 官方文档整理的中文学习摘要，每份文档保留官方来源 URL。上游项目：

- https://github.com/kubernetes/website
- https://kubernetes.io/docs/
- 文档许可：Creative Commons Attribution 4.0 International（CC BY 4.0），详见 https://github.com/kubernetes/website/blob/main/LICENSE

Query 和章节标注由本项目编写，不是 Kubernetes 官方 benchmark。

## 标注格式

每行一个 JSON object：`id` 为唯一 ID，`query` 为检索问题，`relevant_items` 为相关位置列表；其中 `source` 是仓库根目录相对路径，`section` 是 Markdown 标题路径（一级标题 > 二级标题）。

当前数据全部为可回答正样本。不可回答问题应另建拒答评估集，不应混入 Recall 的分母。

## 复现

```bash
uv run python -m scripts.build_knowledge_base_langchain
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5 --min-scores 0.0 0.2 0.3 0.4 0.5 0.6 0.7
uv run python -m scripts.inspect_dense_vectors
uv run pytest -q
```

注意：当前 Precision@K 按 source/page/section 去重后的检索单元计算，不是逐 chunk Precision。具体定义见 `eval/retrieval/metrics.py`。
