# BM25 与 Sparse Retrieval

## 1. Sparse Retrieval 的核心思想

稀疏检索主要依赖词项匹配。文本被分析为词项后，系统根据词项在文档中的出现情况和区分能力计算相关性。与 Dense Retrieval 的语义向量不同，Sparse Retrieval 更擅长匹配明确的关键词、名称和技术标识符。

## 2. BM25 的组成

BM25 是经典的概率相关性排序函数，核心考虑：

- TF（Term Frequency）：词项在当前文档中出现的频率。
- IDF（Inverse Document Frequency）：词项在整个语料中的稀有程度。
- 文档长度归一化：避免长文档仅因包含更多词而获得不合理优势。

常见参数：
- k1：控制词频增长带来的收益饱和速度。
- b：控制文档长度归一化程度。

BM25 的具体分数受语料统计、Analyzer 和参数影响，不应直接与 Dense 的 IP/Cosine 分数相加。

## 3. 倒排索引

倒排索引记录“词项 -> 包含该词项的文档列表”，避免每次查询都扫描全部文档。查询时先分析 Query，再查找相关词项的 postings，计算候选文档分数并排序。

## 4. Analyzer 的作用

Analyzer 决定原始文本如何转化为可检索词项，通常包括：
1. Character filter：对输入文本做预处理。
2. Tokenizer：把文本切分成 Token。
3. Token filter：小写化、停用词过滤、词干处理等。

Analyzer 会直接影响召回。例如技术语料中的 C++、C#、HTTP 2、k8s、Python 包名和中文术语，需要根据真实语料验证分词结果。不能假设通用英文 Analyzer 对中文技术文档一定合适。

## 5. Milvus BM25 Function

Milvus 支持在 Collection Schema 中定义 BM25 Function：输入字段保存原始文本，输出字段为 Sparse Vector。写入时由 Milvus 根据 Analyzer 和 BM25 Function 生成稀疏表示；查询时可以直接提交原始文本进行全文检索。

典型字段：
- Primary Key：实体唯一标识。
- VARCHAR / TEXT：原始文本，启用 Analyzer。
- SPARSE_FLOAT_VECTOR：BM25 Function 的输出字段。

注意：BM25 Function 和 Sparse Vector 的索引配置必须符合当前 Milvus 版本文档；BM25 输出字段使用 BM25 指标，而不是把它当作普通 Dense IP 向量。

## 6. 何时使用 BM25

适合：
- API、函数名、类名、配置项、错误码。
- 版本号、产品名称和专有名词。
- 用户明确给出关键词的查询。
- 需要精确匹配原文措辞的场景。

局限：
- 同义改写和语义表达能力弱于 Dense。
- 分词不合理会导致关键词无法命中。
- 仅关键词匹配可能返回字面相似但语义不相关的内容。

## 参考资料

- Milvus Full Text Search：https://milvus.io/docs/full-text-search.md
- Milvus Full Text Search with LangChain：https://milvus.io/docs/full_text_search_with_langchain.md
