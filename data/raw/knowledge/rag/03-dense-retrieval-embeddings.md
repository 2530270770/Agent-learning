# Dense Retrieval 与 Embedding

## 1. Embedding 是什么

Embedding 模型把文本映射为固定维度的数值向量。语义相近的文本通常在向量空间中距离更近。向量检索通过比较 Query 向量与文档向量，找出语义上相关的候选内容。

```text
Document Chunk -> Embedding Model -> document_vector
User Query     -> Embedding Model -> query_vector
query_vector 与 document_vector 做近邻搜索
```

建库和查询必须使用兼容的 Embedding 模型、维度、预处理方式和向量归一化策略。更换模型通常意味着需要重新生成文档向量。

## 2. 常见相似度度量

### Inner Product（IP）

`IP(A,B) = Σ(A_i × B_i)`。在向量方向和模长都可能变化时，模长也会影响结果。

### Cosine Similarity

`cos(A,B) = (A·B) / (||A|| × ||B||)`，关注向量夹角，忽略模长。

### Euclidean Distance（L2）

`L2(A,B) = sqrt(Σ(A_i-B_i)^2)`。距离越小，通常表示越接近。

当 A、B 都经过 L2 归一化时：

`||A-B||² = 2 - 2(A·B) = 2 - 2cos(A,B)`

因此对单位向量，IP、Cosine 和 L2 会产生一致的排序（数值方向不同）。必须区分“排序等价”和“分数数值相同”。

## 3. Dense Retrieval 的优势和局限

优势：
- 能匹配不同措辞表达的相似语义。
- 不要求 Query 与文档共享完全相同的关键词。
- 适合自然语言问题和概念性描述。

局限：
- 可能忽略精确产品名、类名、函数名、错误码和版本号。
- 向量相似不等于事实相关。
- 领域术语、中文分词和中英混合可能影响效果。
- ANN 索引可能以一定 Recall 损失换取检索速度。

## 4. 评估与调优

至少比较：
1. 不同 Embedding 模型。
2. 是否归一化。
3. IP / COSINE / L2。
4. Chunk Size / Overlap。
5. Top-K 和分数阈值。
6. FLAT 精确检索与 ANN 近似检索。

先建立 FLAT 或其他精确检索基线，再测 ANN 的 Recall 与延迟。不要只根据单条 Query 的 Score 判断模型好坏。

## 5. 项目实践注意事项

本项目的 Dense Retriever 应封装 Query Embedding、VectorStore Search、阈值处理、Metadata 映射和 Retrieval Trace。上层 RAGService 不应依赖 FAISS 或 Milvus 的原生返回对象。

## 参考资料

- Milvus Metric Types：https://milvus.io/docs/metric.md
- Milvus Index Explained：https://milvus.io/docs/index-explained.md
