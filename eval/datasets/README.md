# 医疗健康知识库 RAG 检索评估集

`rag_qa.jsonl` 是与当前 `data/raw/knowledge/` 医疗健康语料逐条对应的中文检索评估集。它用于评估检索器能否找到支持回答的章节，以及在知识库没有覆盖时能否识别边界。

## 当前数据规模

- 正样本：36 条，覆盖 12 篇医疗健康文档，每篇 3 条。
- 负样本：16 条，其中 8 条为医疗近领域未覆盖主题，8 条为非医疗领域问题。
- 总计：52 条。

这些 Query 和章节标注是本项目人工编写的诊断性评估数据，不是临床验证数据、医疗指南原文或公开 benchmark。正样本只标注当前语料中能够支持回答的章节；负样本表示当前知识库没有足够证据回答，不代表现实医学领域不存在相关知识。

## 数据来源与安全边界

正样本来源均位于 `data/raw/knowledge/` 的 12 篇中文健康教育文档。各文档列出对应的健康教育参考来源。评估集不生成诊断结论、药物处方或个体化剂量。

本知识库仅用于健康教育、常见症状理解、初步风险识别和就医准备，不用于自动诊断或替代医生判断。评估问题涉及急症信号时，标注只用于检验能否检索到相应风险提示。

## 标注格式

每行一个 JSON object：

- `id`：唯一样本 ID。
- `query`：用户自然语言问题。
- `answerable`：当前知识库是否包含足够证据回答。
- `relevant_items`：正样本的相关来源和 Markdown 标题路径；负样本必须为空数组。
- `negative_type`：负样本类别，使用 `near_domain` 或 `out_of_domain`。
- `negative_reason`：当前语料无法回答的原因。

每个正样本至少标注一个支持性章节。若问题需要多个章节共同支撑，可在 `relevant_items` 中增加多个标注；不要为了提高命中率而标注仅仅主题相近、实际不能支持回答的章节。

`section` 必须使用来源文件中从一级标题到目标标题的完整 Markdown 标题路径，用 ` > ` 连接；中间层级不能省略。省略层级会导致 `load_dataset()` 校验失败，或使检索结果无法与标签匹配。

## 运行评估

修改医疗知识文档或切分参数后，先重建当前使用的索引，再执行：

```bash
uv run python -m scripts.evaluate_retrieval --dataset eval/datasets/rag_qa.jsonl --top-k 1 3 5
uv run python -m scripts.evaluate_hybrid_retrieval --dataset eval/datasets/rag_qa.jsonl --top-k 1 3 5
uv run python -m scripts.evaluate_reranker --dataset eval/datasets/rag_qa.jsonl --top-k 1 3 5
```

混合检索和重排实验应使用同一份数据集，便于横向比较。不要将旧 Kubernetes 数据集或旧报告中的指标与本医疗数据集的指标直接比较。

## 指标解释

- 正样本用于 Precision@K、Recall@K、MRR 等检索相关性指标。
- 负样本用于 Query-level False Positive Rate / Abstention Rate，分别观察近领域和领域外问题。
- Answerability 指标衡量“阈值后是否返回候选”与数据集可回答标签的一致性，不等于最终 LLM 医疗回答的临床正确率。
- 相似度分数不是概率或模型置信度；阈值需要在独立验证集上校准。
- 本数据集规模较小且由项目作者构造，适合开发阶段回归测试，不足以支持临床安全性或医疗效果声明。

## 历史数据说明

`rag_qa_expanded.jsonl` 和现有历史报告曾用于 Kubernetes / Milvus / RAG 等跨主题工程实验，不作为当前医疗知识库的默认评估集。当前 Dense、Hybrid 和 Reranker 对比统一以 `rag_qa.jsonl` 为准。旧报告保留作历史记录，不应解释为医疗语料上的实验结果。
