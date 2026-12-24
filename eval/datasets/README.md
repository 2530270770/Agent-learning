# RAG Retrieval Evaluation Dataset

本目录的 `rag_qa.jsonl` 是一个可人工审阅的中文 Kubernetes 技术检索评估集，包含可回答正样本和不可回答负样本。

## 当前数据规模

- 正样本：32 条，覆盖 Pod、Service、Volume、ConfigMap。
- 负样本：20 条，包含 Kubernetes 邻近主题困难负样本，以及知识库主题范围之外的问题。
- 总计：52 条。

Query 和章节标注由本项目编写，不是 Kubernetes 官方 benchmark。新增样本是用于检索行为诊断的人工构造测试集，仍需要随着真实使用反馈持续复核。对于一个问题可能由多个章节共同支持的情况，`relevant_items` 应标注所有足以构成有效证据的章节；不要把“唯一最佳章节”误当成“唯一相关章节”。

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
- `relevant_items`：正样本必须非空，记录所有相关来源和 Markdown 标题路径；负样本必须为空数组。
- `negative_type`：负样本类别，例如 `near_domain`（Kubernetes 邻近主题但文档未覆盖）或 `out_of_domain`（知识库范围之外）。
- `negative_reason`：说明为什么当前知识库不能可靠回答该问题。

正负样本分开评估。正样本参与 Precision/Recall/MRR 和 Top-1/Top-K 错误分析；负样本不进入 Recall 分母，而是计算 Query-level False Positive Rate（检索器仍返回至少一个候选的负样本比例）和 Abstention Rate（检索器返回空结果的负样本比例）。

## 运行

修改知识文档或 chunk 配置后，重建向量索引。切分参数单位是字符数，不是 token 数：

```bash
# 当前默认配置
uv run python -m scripts.build_knowledge_base_langchain

# 对比不同 chunk 尺寸（每次构建会覆盖当前本地 FAISS 索引）
uv run python -m scripts.build_knowledge_base_langchain --chunk-size 300 --chunk-overlap 50
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5 --min-scores 0.0 0.2 0.3 0.4 0.5 0.6 0.7 --output eval/reports/dense_chunk300.json --markdown-output eval/reports/dense_chunk300.md

uv run python -m scripts.build_knowledge_base_langchain --chunk-size 500 --chunk-overlap 80
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5 --min-scores 0.0 0.2 0.3 0.4 0.5 0.6 0.7 --output eval/reports/dense_chunk500.json --markdown-output eval/reports/dense_chunk500.md

uv run python -m scripts.build_knowledge_base_langchain --chunk-size 800 --chunk-overlap 120
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5 --min-scores 0.0 0.2 0.3 0.4 0.5 0.6 0.7 --output eval/reports/dense_chunk800.json --markdown-output eval/reports/dense_chunk800.md
```

注意：每次构建都会覆盖 `data/index/langchain_faiss`。每组实验使用不同的 `--output` 和 `--markdown-output` 文件名，避免覆盖前一组报告。索引目录中的 `index_manifest.json` 会记录 chunk 参数、切分策略、Embedding、归一化方式和 chunk 数量；评估报告会读取该 manifest，避免把 chunk 配置写死在脚本中。

报告输出到 `eval/reports/dense_baseline.json` 和 `eval/reports/dense_baseline.md`。JSON 报告保留正样本逐条 Top-K 证据、负样本最高原始分数和 Top-K 证据，并增加正负样本原始 Top-1 分数分布、Query-level answerability confusion matrix，便于分析阈值的取舍。

## 指标定义与边界

- 指标对 Query 做宏平均。
- **Precision@K**：Top-K 中命中的去重 source/page/section 单元数除以固定 K。即使实际返回不足 K 条，分母仍是 K。
- **Precision@Returned**：命中的去重评估单元数除以实际返回的去重评估单元数。它描述返回结果纯度，不应替代固定 K 的 Precision@K。
- **Recall@K**：Top-K 命中的 relevant_items 数量除以人工标注 relevant_items 数量；一条 Query 可以标注多个相关章节。
- **MRR**：使用首次命中的 chunk 排名。
- **正样本 Empty Rate**：阈值过滤后无结果的正样本比例。
- **负样本 False Positive Rate / Abstention Rate**：Query-level 指标，与 K 无关。负样本只要仍返回至少一个候选就计为 false positive；并分别报告 `near_domain` 与 `out_of_domain` 两类误检率。
- **Answerability Precision / Recall / Specificity / F1 / Accuracy**：把“阈值后是否返回候选”视为检索器对知识库可回答性的二分类预测。它不等于最终 LLM 答案正确率。
- **Raw Top-1 score 分布**：分别统计正样本 Top-1、正样本相关章节候选、负样本 Top-1 的分位数，用于观察分数重叠。相似度不是概率，也不是模型置信度。
- Query 和文档向量均 L2 归一化时，FAISS IndexFlatIP 的内积等于 cosine similarity。
- 阈值不是置信度。不能仅凭某个分数将检索结果解释为正确概率。

## 当前 Dense Retrieval 配置

- Embedding：`BAAI/bge-small-zh-v1.5`，512 维，文档和 Query 都做 L2 normalize。
- Query instruction：`为这个句子生成表示以用于检索相关文章：`，只加在 Query 侧。
- FAISS：`IndexFlatIP` + `MAX_INNER_PRODUCT`，精确内积检索。
- Chunking：按 Markdown 标题路径分段，再在每个章节内递归切分；不同章节不会混合到同一个 chunk。每个 chunk 正文前保留完整章节路径。
- 当前默认 chunk_size=500、chunk_overlap=80，单位为字符。应通过上面的 300/50、500/80、800/120 对照实验选择配置，而不是预设更大或更小一定更好。
- 当前阶段先不把阈值调参和 Embedding 模型替换混在一起；固定模型、语料和评估集，单独比较 chunk 配置，才能判断变化来自哪里。

## 扩展评估集：rag_qa_expanded.jsonl

为避免原始 52 条 Query 主要集中在 Kubernetes 少数章节的问题，新增了跨主题扩展集：

- 总计：143 条 Query。
- 可回答正样本：95 条。
- 不可回答负样本：48 条。
- 组成：原始 `rag_qa.jsonl` 的 52 条 + 新增 91 条。
- 新增正样本覆盖 Milvus、RAG、Agent、LangChain、Python Infra 等主题。
- 新增负样本包含近邻主题和知识库范围外的问题。

运行 Dense / Sparse / Hybrid 对比：

```bash
uv run python -m scripts.evaluate_hybrid_retrieval --dataset eval/datasets/rag_qa_expanded.jsonl
```

只对比 Dense 与 Hybrid：

```bash
uv run python -m scripts.evaluate_hybrid_retrieval --dataset eval/datasets/rag_qa_expanded.jsonl --modes dense hybrid
```

注意事项：

1. 扩展集是人工编写的诊断性评估集，不是公开 benchmark；新增 Query 的相关章节标签按知识文档标题标注，仍建议抽样人工复核。
2. 这份扩展集主要用于当前知识库的跨主题检索评估。负样本的 `answerable=false` 表示知识库没有足够证据回答，不代表检索器必须返回空候选；要评估拒答能力，仍需单独校准阈值。
3. 不要用扩展集反复调参后再把同一份结果当作无偏最终测试结果。建议后续从真实用户 Query 建立独立测试集，并按 Query 类型分层报告指标。
4. 如果知识文档发生修改，先检查所有 `relevant_items` 的 source / section 标注是否仍有效，再重建 Dense 与 BM25 索引。

