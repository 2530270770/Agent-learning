# BM25 与 Milvus Sparse Retriever

本文记录项目阶段 3 的第一段：Milvus 原生 BM25 Function 和独立 Sparse Retriever。当前范围不包括 Hybrid Search、RRF 或 Reranker。

## 1. Dense 与 Sparse

Dense Retrieval 将 Query 编码成稠密向量，通过语义相似度召回，擅长同义表达和自然语言语义。Sparse Retrieval 根据词项匹配及其重要性打分，更适合类名、函数名、错误码、配置项和技术术语。

| 对比 | Dense | Sparse BM25 |
|---|---|---|
| Query | Query Embedding | 原始文本 |
| 文档表示 | 固定维度 Float Vector | 高维稀疏词项权重 |
| 匹配 | 语义相似度 | 词项匹配 |
| 分数 | IP/COSINE/L2 | BM25 relevance |

Sparse 不是指文本短，而是词项空间维度很大，每个文档只激活其中少数词项，因此大多数维度为零。

## 2. BM25 公式

BM25 主要由 TF、IDF 和文档长度归一化组成。

### TF：词频

TF 表示词项在当前文档中的出现次数。出现多次通常意味着相关性更高，但增益应逐渐饱和：

$$
\frac{f(q_i,D)(k_1+1)}{f(q_i,D)+k_1}
$$

k1 控制词频增益的饱和速度。

### IDF：逆文档频率

IDF 衡量词项在整个语料中的稀有程度。常见词区分能力弱，稀有词通常更有区分力：

$$
IDF(q_i)=\log\left(1+\frac{N-n(q_i)+0.5}{n(q_i)+0.5}\right)
$$

N 是语料文档总数，n(q_i) 是包含词项 q_i 的文档数。

### 文档长度归一化

$$
K=k_1\left(1-b+b\frac{|D|}{avgdl}\right)
$$

|D| 是当前文档长度，avgdl 是平均文档长度，b 控制长度归一化强度。b=0 不归一化，b=1 完全归一化。

### BM25 总分

$$
BM25(Q,D)=\sum_{q_i\in Q} IDF(q_i)\cdot
\frac{f(q_i,D)(k_1+1)}{f(q_i,D)+K}
$$

Milvus 2.6 的 k1 建议范围为 [1.2, 2.0]，默认 1.2；b 的范围为 [0, 1]，默认 0.75。它们是可调参数，不保证对所有语料最优。

## 3. 倒排索引与 Sparse Vector

倒排索引把“文档包含哪些词”反向组织成“某个词出现在哪些文档”。

示例：
- D1: milvus, bm25, function
- D2: milvus, sparse, search
- D3: faiss, dense, search

倒排表：
- milvus → D1,D2
- bm25 → D1
- search → D2,D3

查询 milvus bm25 时，系统访问相关词项的倒排列表，而不是逐文档扫描全部词项。Sparse Vector 把词项映射到高维词项空间，只存储非零维度及其权重。

## 4. Analyzer

Analyzer 是文本分析流程，主要包含 Tokenizer（分词）和 Filter（过滤、大小写归一化、去停用词等）。

项目内容主要是中文与英文技术标识符混合，因此 Sparse Collection 使用 Milvus 内置 chinese Analyzer。它使用 Jieba 分词，并过滤保留中文、字母和数字的词项。

需要关注：
- 文档和 Query 必须使用一致的 Analyzer。
- 需要评估 Kubernetes、HTTPServer、CUDA_VISIBLE_DEVICES 等技术标识符的分词表现。
- 项目专有名词可以考虑加入自定义 Jieba 词典。
- 修改 Analyzer 通常需要重建倒排索引。
- 使用 Milvus run_analyzer 检查实际 Token 序列，不要只凭肉眼判断。

## 5. Milvus BM25 Function

Schema 需要三个要素：
1. content：VARCHAR 文本字段，开启 enable_analyzer。
2. sparse_embedding：SPARSE_FLOAT_VECTOR 字段。
3. BM25 Function：把 content 映射到 sparse_embedding。

核心代码：

```python
from pymilvus import DataType, Function, FunctionType

schema.add_field(
    field_name="content",
    datatype=DataType.VARCHAR,
    max_length=65535,
    enable_analyzer=True,
    analyzer_params={"type": "chinese"},
)
schema.add_field(
    field_name="sparse_embedding",
    datatype=DataType.SPARSE_FLOAT_VECTOR,
)
schema.add_function(Function(
    name="content_bm25",
    input_field_names=["content"],
    output_field_names=["sparse_embedding"],
    function_type=FunctionType.BM25,
))
```

注意：k1/b 是创建 Sparse 索引时写入的参数。修改 .env 中的值不会自动修改已有 Collection 的索引配置；当前构建脚本的 reset 只清空记录，不会重建 Schema 或索引。需要应用新的 k1/b 时，应先备份数据，再删除并重新创建独立的 `knowledge_chunks_sparse` Collection，然后重新构建。

Sparse 字段建立倒排索引：

```python
index_params.add_index(
    field_name="sparse_embedding",
    index_type="SPARSE_INVERTED_INDEX",
    metric_type="BM25",
    params={
        "inverted_index_algo": "DAAT_MAXSCORE",
        "bm25_k1": 1.2,
        "bm25_b": 0.75,
    },
)
```

写入时只传原文 content 和 Dense embedding。Milvus Function 自动生成 Sparse Vector，应用无需自行维护词典、计算词频或提交 sparse_embedding。

查询时传入原始文本：

```python
client.search(
    collection_name="knowledge_chunks_sparse",
    data=["Milvus BM25 Function"],
    anns_field="sparse_embedding",
    search_params={"metric_type": "BM25", "params": {}},
    limit=5,
)
```

Milvus 使用字段 Analyzer 处理 Query，再执行 BM25。

## 6. 本项目代码结构

| 文件 | 职责 |
|---|---|
| app/rag/vector_store.py | Collection Schema、BM25 Function、Sparse Index、search_sparse |
| app/rag/vector_store_factory.py | 选择 Milvus 后端及 Collection |
| app/rag/sparse_retriever.py | 原始 Query → BM25 Search → RetrievalCandidate / RetrievalTrace |
| app/rag/factory.py | get_sparse_retriever() |
| app/rag/indexing.py | 文档加载、切块、Dense Embedding、写入 Sparse Collection |
| scripts/build_knowledge_base_langchain.py | --bm25 构建开关 |
| app/config.py | Sparse Collection、k1、b 配置 |

Dense Collection 保持 knowledge_chunks；Sparse 使用独立 knowledge_chunks_sparse，避免旧 Collection 缺少 Sparse 字段造成不兼容，也保留 Dense baseline。

## 7. 调用链

```text
get_sparse_retriever()
  └─ create_vector_store(backend=milvus, enable_bm25=True)
      └─ MilvusVectorStore → knowledge_chunks_sparse

MilvusSparseRetriever.retrieve(query)
  └─ store.search_sparse(query)
      └─ MilvusClient.search(data=[原始 query], anns_field=sparse_embedding)
  └─ VectorSearchHit[]
  └─ ChunkRecord
  └─ RetrievalCandidate(retriever=sparse, sparse_rank=...)
  └─ RetrievalResult + RetrievalTrace(retrieval_mode=sparse)
```

Sparse Retriever 的 retrieve() 查询路径不调用 EmbeddingModel.encode_query()，直接把原始文本交给 Milvus。不过当前 get_sparse_retriever() 工厂仍会实例化 BGE 模型，只为了读取 Dense 字段所需的向量维度；因此首次创建 Sparse Retriever 仍有模型加载开销。Dense Retriever 的 Query Embedding → Dense Search 路径保持不变，默认工厂也仍然返回 Dense Retriever。

## 8. 构建与查询

启动 Milvus：

```powershell
docker compose -f docker-compose.milvus.yml up -d
```

安装依赖（如果尚未安装）：

```powershell
uv sync --extra milvus
```

构建独立 Sparse Collection：

```powershell
uv run python -m scripts.build_knowledge_base_langchain --backend milvus --bm25
```

注意：该命令会 reset 并重建 knowledge_chunks_sparse，不会清空 Dense Collection。不要在希望保留 Sparse 数据时重复执行。

Python 查询：

```python
from app.rag.factory import get_sparse_retriever

retriever = get_sparse_retriever()
result = retriever.retrieve(
    "Milvus BM25 Function 如何生成 Sparse Vector？",
    top_k=5,
    min_score=None,
)
for item in result.candidates:
    print(item.rank, item.raw_score, item.chunk.source, item.chunk.content)
print(result.trace.retrieval_mode)  # sparse
```

BM25 分数与 Dense IP/COSINE 分数不可直接比较。默认不设置 min_score，先观察实际语料的分数分布。

## 9. 当前阶段边界

已实现到独立 Sparse Retriever：BM25 Function、Analyzer、Sparse Vector 字段、倒排索引、BM25 查询、统一 RetrievalCandidate 和 RetrievalTrace。

尚未实现：Hybrid Search、RRF、Reranker。还需要在本地 Milvus v2.6.27 执行真实 Collection 创建、知识库构建和查询验证；单元测试不等于真实 Milvus 集成测试。

下一阶段再使用两个 AnnSearchRequest 执行 Dense + Sparse Hybrid Search，并通过 RRF 融合排名。
