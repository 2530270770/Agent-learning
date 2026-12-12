# Milvus 核心知识：从 FAISS 本地检索迁移到 Milvus 向量数据库

> 这份笔记是 RAG 项目从 **FAISS 本地向量检索** 迁移到 **Milvus 向量数据库** 时需要掌握的核心知识。
> 主线：把「向量存在应用进程内的 FAISS Index 对象」换成「独立的向量数据库服务」，同时让上层 `Retriever` / `RAGService` 保持稳定。

---

## 0. 整体认识

迁移前的 RAG 项目大致是：

```text
Documents
    |
    v
Document Chunking
    |
    v
Embedding Model
    |
    v
FAISS Index
    |
    v
Retriever
    |
    v
RAGService
    |
    v
LLM
```

引入 Milvus 后，核心变化是：**向量的存储、索引管理和相似度检索不再由应用程序中的 FAISS 对象负责，而是交给独立的向量数据库服务。**

```text
Documents
    |
    v
Document Chunking
    |
    v
Embedding Model
    |
    v
Milvus Collection
    |
    +--- Primary Key
    +--- Dense Vector
    +--- Metadata
    +--- ANN Index
    |
    v
Retriever
    |
    v
RAGService
    |
    v
LLM
```

下面逐项讲解，并尽量结合 RAG 场景。

---

## 1. Collection 和普通 SQL Table 的区别

Milvus 是专门面向向量检索的数据库，但它也有类似关系型数据库的组织方式。

| SQL 数据库     | Milvus            |
| ----------- | ----------------- |
| Database    | Database          |
| Table       | Collection        |
| Row         | Entity            |
| Column      | Field             |
| Primary Key | Primary Key       |
| SQL 查询      | Vector Search     |
| B-tree 等索引  | HNSW、IVF 等 ANN 索引 |

### 1.1 什么是 Collection？

可以把 Collection 理解为 Milvus 中的一张表。

假设 RAG 系统需要保存知识库中的文档切片：

```text
chunk_001:
    content   = "Milvus 是一个向量数据库..."
    embedding = [0.12, 0.34, 0.56, ...]
    source    = "milvus.pdf"
    page      = 10

chunk_002:
    content   = "HNSW 是一种图索引..."
    embedding = [0.21, 0.45, 0.67, ...]
    source    = "vector_db.pdf"
    page      = 20
```

可以创建一个 Collection：

```text
Collection: knowledge_chunks
```

其中每条记录包含：

```text
id
chunk_id
content
embedding
source
page
```

### 1.2 和普通 SQL Table 有什么区别？

两者最重要的区别在于设计目标。

普通 SQL Table 主要面向结构化数据查询：

```sql
SELECT *
FROM users
WHERE age > 18;
```

这类查询主要根据字段值进行筛选、关联和聚合。

Milvus Collection 则主要面向向量相似度搜索：

```text
用户问题：
什么是 HNSW 索引？
        |
        v
Embedding Model
        |
        v
Query Vector
        |
        v
Milvus 在大量文档向量中寻找最相似的 Top K
```

它不是简单地判断两个字段是否相等，而是计算向量之间的距离或相似度。

**注意：Collection 并不是只能存向量。**

它同样可以存储字符串、整数、布尔值等普通字段，例如：

| id | content  | embedding    | source |
| -- | -------- | ------------ | ------ |
| 1  | Milvus 介绍 | [0.1, 0.2, ...] | a.pdf  |
| 2  | HNSW 介绍   | [0.3, 0.4, ...] | b.pdf  |

所以可以把 Collection 理解成：

> 一种针对向量检索场景优化的数据集合，既保存向量，也保存与向量相关的业务数据。

---

## 2. Dense Vector 字段维度为什么固定？

这是一个非常重要的设计问题。

### 2.1 什么是 Dense Vector？

Dense Vector（稠密向量）就是一个固定长度的浮点数数组，例如：

```text
embedding = [0.12, 0.34, 0.56, 0.78]
```

它的维度是 4。

实际项目中，Embedding 模型通常会产生几百到几千维的向量，例如 `BAAI/bge-small-zh-v1.5` 的输出维度是 512：

```python
embedding = model.encode("什么是向量数据库")
# 结果形如 [0.123, 0.234, ...]，一共 512 个元素
```

### 2.2 为什么维度必须固定？

假设 Collection 中有两条数据：

```text
vector_1 = [0.1, 0.2, 0.3, 0.4]   # 4 维
vector_2 = [0.5, 0.6, 0.7]        # 3 维
```

一个是 4 维，一个是 3 维，这时就无法直接计算标准的向量内积：

$$
A \cdot B = \sum_{i=1}^{n} a_i b_i
$$

因为两个向量的元素无法一一对应。同样，欧氏距离：

$$
d(A,B) = \sqrt{\sum_{i=1}^{n}(a_i - b_i)^2}
$$

也要求维度一致。

因此 Milvus 在创建 Collection 时，就需要定义向量字段的维度：

```python
FieldSchema(
    name="embedding",
    dtype=DataType.FLOAT_VECTOR,
    dim=512,
)
```

此后写入的所有向量都必须是 512 维。

### 2.3 更深一层：为什么不能随意更换 Embedding 模型？

假设：

```text
模型 A：输出 512 维
模型 B：输出 768 维
```

原来的 Collection 是 `embedding dim = 512`。如果直接用模型 B 生成 Query Vector（768 维），就无法在原 Collection 中执行向量搜索。

即使两个模型恰好都是 512 维，也不代表它们的向量空间一致：不同模型学习到的向量分布和语义空间可能不同。

所以：

> **更换 Embedding 模型通常需要重新生成文档向量，并重新建立向量索引。**

---

## 3. Primary Key 和 chunk_id 如何设计？

这里涉及两个概念：

- **Primary Key**：数据库记录的唯一标识。
- **chunk_id**：RAG 业务层对文档切片的标识。

两者可以相同，但不一定必须相同。

### 3.1 Primary Key

Primary Key（主键）用于唯一标识 Collection 中的一条记录：

| id | content         |
| -- | --------------- |
| 1  | Milvus 是向量数据库   |
| 2  | HNSW 是图索引       |
| 3  | IVF 是倒排文件索引     |

这里的 `id` 就是 Primary Key。

在 Milvus 中，可以定义自增主键：

```python
FieldSchema(
    name="id",
    dtype=DataType.INT64,
    is_primary=True,
    auto_id=True,
)
```

其中：

- `INT64`：主键类型为 64 位整数。
- `is_primary=True`：声明为主键。
- `auto_id=True`：由 Milvus 自动生成 ID。

也可以自己生成主键：

```python
FieldSchema(
    name="id",
    dtype=DataType.VARCHAR,
    is_primary=True,
    max_length=128,
)
```

### 3.2 chunk_id

chunk_id 是业务层面的文档切片 ID，例如把 `milvus.pdf` 切分后：

```text
原始文档：
milvus.pdf
    |
    +--- chunk_001
    +--- chunk_002
    +--- chunk_003
```

可以设计：

```text
chunk_id = "milvus.pdf:page10:chunk001"
```

它表达了：

- 来源文档：milvus.pdf
- 页码：10
- 切片编号：001

### 3.3 推荐的数据结构

对于 RAG 项目，建议区分数据库主键和业务 chunk_id：

| 字段        | 类型           | 作用        |
| --------- | ------------ | --------- |
| id        | INT64        | Milvus 主键 |
| chunk_id  | VARCHAR      | 业务切片 ID   |
| content   | VARCHAR      | 切片文本      |
| embedding | FLOAT_VECTOR | 稠密向量      |
| source    | VARCHAR      | 来源文件      |
| page      | INT64        | 页码        |
| metadata  | JSON         | 其他扩展元数据   |

例如：

```text
id        = 10001
chunk_id  = "milvus.pdf:10:001"
content   = "HNSW 是一种基于图的 ANN 索引..."
embedding = [0.12, 0.34, ...]
source    = "milvus.pdf"
page      = 10
```

为什么要区分？

- `id` 负责数据库层面的唯一性。
- `chunk_id` 负责业务层面的追踪、去重和更新。

例如重新导入某份文档时，可以通过 chunk_id 判断哪些切片需要更新。

不过要注意：**如果选择自动生成主键，不能直接把它当作业务去重依据。**（自增 ID 在重建 Collection 后会变化，两次导入同一份文档会得到不同的 id。）

---

## 4. HNSW、IVF 等 ANN 索引的差别

这是 Milvus 中非常核心的内容。

### 4.1 为什么需要 ANN？

假设知识库有 100 万个 Chunk，每个 Chunk 对应一个 512 维向量。当用户提出问题时：

```text
Query Vector
        |
        v
把 Query Vector 和 100 万个文档向量逐一计算距离，然后排序
```

这种方式叫 **FLAT：暴力精确检索**，时间复杂度大致为：

$$
O(ND)
$$

其中 $N$ 是向量数量，$D$ 是向量维度。数据量增大时，计算开销会迅速增大。

于是就有了 ANN：

> **ANN = Approximate Nearest Neighbor，近似最近邻搜索。**
> 核心目标：不必遍历全部向量，而是通过索引结构快速找到足够接近的 Top K。

关键点是：**ANN 用一定程度的检索精度换取检索速度。**

### 4.2 HNSW（基于图的索引）

HNSW 全称 **Hierarchical Navigable Small World**，即分层导航小世界图索引。

核心思想：**把向量组织成图，通过图上的邻居关系寻找相似向量。**

```text
Layer 2:       A -------- G

Layer 1:    A --- C --- G --- J

Layer 0:  A-B-C-D-E-F-G-H-I-J-K
```

搜索时：

1. 从上层稀疏图的入口节点开始。
2. 找到更接近 Query Vector 的节点。
3. 进入下一层继续搜索。
4. 最后在底层图中寻找候选近邻。

主要参数：

| 参数             | 含义               |
| -------------- | ---------------- |
| M              | 每个节点维护的最大连接数相关参数 |
| efConstruction | 建索引时搜索候选邻居的范围    |
| ef             | 查询时搜索候选邻居的范围     |

一般而言：

- M 增大：图连接更丰富，内存开销增加。
- efConstruction 增大：通常有利于构建更好的图，但建索引更慢。
- ef 增大：通常召回率提高，但查询开销也增加。

特点：

- 查询速度通常较快。
- 召回率较高。
- 内存占用相对较大。
- 建索引成本较高。

适合需要较低查询延迟、内存资源相对充足的场景。

### 4.3 IVF（基于聚类的索引）

IVF 全称 **Inverted File Index**。核心思想：**先将向量划分成多个聚类，再只搜索部分聚类。**

假设有 100 万条向量，首先使用聚类算法将其分成 1000 个 Cluster：

```text
100万条向量
    |
    v
K-Means 聚类
    |
    +--- Cluster 1
    +--- Cluster 2
    +--- Cluster 3
    ...
    +--- Cluster 1000
```

每个 Cluster 有一个中心向量（Centroid）。

查询时：

1. 计算 Query Vector 与各个中心点的距离。
2. 找到最近的几个 Cluster。
3. 只在这些 Cluster 中搜索。
4. 返回 Top K。

主要参数：

| 参数     | 含义          |
| ------ | ----------- |
| nlist  | 聚类中心的数量     |
| nprobe | 每次查询搜索多少个 Cluster |

例如 `nlist = 1000`、`nprobe = 10`，表示总共建立 1000 个聚类，查询时只探测其中 10 个。

通常：

- nprobe 越大，召回率越高。
- nprobe 越大，查询计算量越大。
- nlist 影响聚类粒度和索引结构。

### 4.4 HNSW 和 IVF 对比

| 对比维度 | HNSW    | IVF           |
| ---- | ------- | ------------- |
| 核心结构 | 多层图     | 聚类倒排列表        |
| 搜索方式 | 图导航     | 搜索部分聚类        |
| 查询参数 | ef      | nprobe        |
| 内存开销 | 通常较高    | 取决于配置         |
| 建索引  | 图构建     | 聚类和倒排列表构建     |
| 适用场景 | 低延迟、高召回 | 大规模数据、可调节搜索范围 |

还有一个重要概念：

> **ANN 索引不代表一定比 FLAT 更好。**

如果只有几百条或者几千条向量，FLAT 可能就足够了。而且 FLAT 是精确检索，ANN 是近似检索。

对于这个项目，先理解 FLAT 的精确检索，再使用 HNSW，是一个很好的学习顺序。

---

## 5. COSINE、IP、L2 的距离语义

这三个指标决定了 Milvus 如何判断两个向量是否相似。

### 5.1 L2：欧氏距离

$$
d(A,B) = \sqrt{\sum_{i=1}^{n}(a_i - b_i)^2}
$$

例如 $A = [1, 2]$、$B = [4, 6]$：

$$
d(A,B) = \sqrt{(1-4)^2 + (2-6)^2} = 5
$$

特点：

- 距离越小，越相似。
- 反映向量在空间中的实际距离。

因此 **L2 是越小越好的指标**。

### 5.2 IP：Inner Product（内积）

$$
IP(A,B) = \sum_{i=1}^{n} a_i b_i
$$

例如 $A = [1, 2]$、$B = [3, 4]$：

$$
IP(A,B) = 1 \times 3 + 2 \times 4 = 11
$$

特点：

- 内积越大，通常代表越相似。
- 不仅受方向影响，也受向量模长影响。

因此 **IP 是越大越好的指标**。

### 5.3 COSINE：余弦相似度

$$
Cosine(A,B) = \frac{A \cdot B}{\|A\|\|B\|}
$$

特点：

- 越接近 1，方向越相似。
- 等于 0，两个向量正交。
- 越接近 -1，方向越相反。

它主要关注方向，而不是向量长度。

### 5.4 三者之间的关系

联系前面学过的 L2 Normalize：如果两个向量都进行了 L2 归一化（$\|A\| = \|B\| = 1$），那么：

$$
Cosine(A,B) = IP(A,B)
$$

也就是说：

> **当向量都经过 L2 Normalize 后，IP 和 Cosine 的计算结果相同。**

另外：

$$
\|A - B\|^2 = 2 - 2(A \cdot B)
$$

因此对于归一化向量，三者产生相同的近邻排序。

**记住这个表：**

| Metric | 优化方向 | 计算含义  |
| ------ | ---- | ----- |
| COSINE | 越大越好 | 方向相似度 |
| IP     | 越大越好 | 向量内积  |
| L2     | 越小越好 | 欧氏距离  |

对于之前使用的 BGE Embedding，如果文档向量和 Query 向量都做了 L2 Normalize，那么可以考虑使用 IP 作为检索指标。

但要确保 **建库和查询使用一致的模型、预处理方式和度量语义**。

---

## 6. Metadata Filter 如何缩小检索范围？

这是 RAG 中非常实用的功能。

先看一个问题：知识库中有 100 万条 Chunk，一次 Embedding Search 返回 Top 5：

```text
100万条 Chunk
    |
    v
Embedding Search
    |
    v
返回 Top 5
```

但用户问：

> 帮我查找 milvus.pdf 中关于 HNSW 的内容。

实际上只需要搜索 `milvus.pdf` 中的向量，不需要搜索整个知识库，这时就可以使用 Metadata Filter。

### 6.1 什么是 Metadata？

Metadata 就是和文档内容关联的元数据，例如：

```json
{
  "chunk_id": "milvus.pdf:10:001",
  "source": "milvus.pdf",
  "page": 10,
  "category": "database",
  "created_at": 1765000000
}
```

其中：

- `source`：来源文件。
- `page`：所在页码。
- `category`：文档类别。
- `created_at`：创建时间。

这些字段不参与 Embedding 的计算，而是用于描述和筛选文档。

### 6.2 Metadata Filter 的工作过程

假设有以下数据：

| chunk_id  | source     | category    |
| --------- | ---------- | ----------- |
| chunk_001 | milvus.pdf | database    |
| chunk_002 | faiss.pdf  | database    |
| chunk_003 | python.pdf | programming |
| chunk_004 | mysql.pdf  | database    |

用户提出问题：查找 milvus.pdf 中关于 HNSW 的内容。

可以设置过滤条件：

```python
filter = 'source == "milvus.pdf"'
```

然后执行向量检索：

```python
results = collection.search(
    data=[query_embedding],
    anns_field="embedding",
    param={
        "metric_type": "IP",
        "params": {"ef": 64},
    },
    limit=5,
    filter='source == "milvus.pdf"',
    output_fields=["content", "source", "page"],
)
```

这里有两个操作：

1. **Metadata Filter**：筛选出 source 为 milvus.pdf 的记录。
2. **Vector Search**：在符合条件的记录中寻找最相似的向量。

可以理解为：

```text
知识库中的全部 Chunk                     1,000,000
        |
        v
Metadata Filter: source == "milvus.pdf"     5,000
        |
        v
ANN Vector Search 在符合条件的向量中搜索      Top 5
```

这里的数字只是举例。

### 6.3 Metadata Filter 有什么价值？

**第一，缩小搜索范围。**

比如只检索指定用户、指定文档、指定知识库中的内容。

**第二，实现多租户隔离。**

假设一个 RAG 系统服务多个用户：

```text
user_001
    +--- chunk_001
    +--- chunk_002

user_002
    +--- chunk_003
    +--- chunk_004
```

用户 001 查询时：

```python
filter = 'user_id == "user_001"'
```

这样就可以限制检索范围。

> 注意：生产环境中还需要由**服务端可信地生成过滤条件**，不能让用户任意指定 `user_id` 来绕过数据隔离。

**第三，实现业务检索。**

例如：

```python
filter = 'category == "database" and page >= 10'
```

只搜索数据库类文档的第 10 页及之后的内容。

### 6.4 Filter 和 Vector Search 的区别

两者解决的是不同的问题：

| 操作              | 解决的问题       |
| --------------- | ----------- |
| Metadata Filter | 哪些数据允许参与搜索？ |
| Vector Search   | 哪些数据和问题最相似？ |

它们可以组合使用。

还有一点需要注意：Metadata Filter 并不意味着 Milvus 一定先物理删除或单独提取所有符合条件的数据。Milvus 会根据过滤条件和执行策略完成过滤与向量搜索。过滤策略、索引类型以及数据分布都会影响实际执行效率。

---

## 7. Milvus Client 的连接生命周期

这里开始进入工程设计层面。需要区分：

- **Milvus Server**：真正运行数据库服务的进程。
- **Milvus Client**：Python 应用用来访问数据库的客户端。

```text
你的 RAG 应用
    RAGService / Retriever
        |
        v
Milvus Client（Python SDK，负责连接和发送请求）
        |
        v
Milvus Server（Collection / Index / Vector Search）
        |
        v
底层存储与计算资源
```

### 7.1 Client 是什么？

例如使用 PyMilvus：

```python
from pymilvus import MilvusClient

client = MilvusClient(uri="http://localhost:19530")
```

其中：

- `MilvusClient`：客户端类。
- `uri`：Milvus 服务地址。
- `localhost`：Milvus 服务所在机器。
- `19530`：Milvus 默认服务端口。

> 注意：这**并不是创建了一个 Milvus 数据库**，而是创建了一个访问数据库的客户端。

### 7.2 连接生命周期

一个比较合理的应用生命周期：

```text
应用启动
   |
   v
创建 MilvusClient
   |
   v
检查服务是否可用
   |
   v
初始化 Collection / Index
   |
   v
处理用户请求
   |
   +--- Embedding
   |
   +--- Vector Search
   |
   +--- 获取检索结果
   |
   v
应用运行期间复用 Client
   |
   v
应用关闭
   |
   v
关闭 Client
```

重点是：**不要每次用户请求都创建一个新的 MilvusClient。**

例如，不推荐：

```python
def retrieve(query):
    client = MilvusClient(uri="http://localhost:19530")   # 每次请求都新建
    return client.search(...)
```

每次调用 `retrieve` 都创建客户端，会增加不必要的连接管理开销。

更合理的是：

```python
class MilvusVectorStore:
    def __init__(self, uri: str):
        self.client = MilvusClient(uri=uri)

    def search(self, query_vector):
        return self.client.search(
            collection_name="knowledge_chunks",
            data=[query_vector],
            anns_field="embedding",
            limit=5,
        )

    def close(self):
        self.client.close()
```

然后在应用启动时创建：

```python
vector_store = MilvusVectorStore(uri="http://localhost:19530")
```

应用运行期间复用它。应用退出时：

```python
vector_store.close()
```

实际工程中，如果使用 FastAPI，可以在 lifespan 中统一创建和释放资源。

### 7.3 为什么不应该每次请求都创建 Client？

主要是：

1. 避免反复创建连接资源。
2. 降低请求处理开销。
3. 统一管理数据库客户端。
4. 方便应用关闭时释放资源。
5. 更方便做健康检查和异常处理。

还有一个细节：Client 是否可以在多个线程或异步任务之间共享，需要遵循当前 PyMilvus 版本的线程安全和并发使用约定。**不能仅仅因为它是一个实例，就假设所有并发场景都安全。**

---

## 8. 数据写入、Flush、索引构建和查询之间的关系

这是 Milvus 使用中非常容易混淆的一部分。从数据写入开始看。

### 8.1 Insert：写入数据

假设已经完成文档切分和 Embedding：

```python
data = [
    {
        "chunk_id": "milvus.pdf:10:001",
        "content": "HNSW 是一种基于图的 ANN 索引",
        "embedding": [0.12, 0.34, ...],
        "source": "milvus.pdf",
    }
]
```

通过 Client 写入：

```python
client.insert(
    collection_name="knowledge_chunks",
    data=data,
)
```

Insert 的作用：把数据提交给 Milvus。

但这里需要注意：

> **Insert 成功 ≠ 数据已经完成持久化，也 ≠ 已经建立好 ANN 索引。**

### 8.2 Flush：将数据持久化

Milvus 采用分布式存储和计算架构，数据写入后不是简单地立即变成一个已经完成索引构建的静态文件。可以先理解为：

```text
Insert
  |
  v
数据进入写入流程
  |
  v
Growing Segment
  |
  v
Flush
  |
  v
持久化到存储
```

这里有两个重要概念：

- **Growing Segment**：仍在增长、接收写入的数据段。
- **Sealed Segment**：不再接收新数据、可以进一步进行整理和索引处理的数据段。

Flush 会推动数据持久化，并促使相关数据段进入后续处理流程：

```python
client.flush(collection_name="knowledge_chunks")
```

但要注意：

> **Flush 不等于创建 ANN 索引**，也不意味着整个数据集都已经完成索引构建。

另外，Milvus 具备自动 Flush 和后台数据管理机制，通常不应该在每条数据插入后都手动 Flush。

### 8.3 Create Index：建立向量索引

例如建立 HNSW：

```python
index_params = client.prepare_index_params()
index_params.add_index(
    field_name="embedding",
    index_type="HNSW",
    metric_type="IP",
    params={
        "M": 16,
        "efConstruction": 200,
    },
)

client.create_index(
    collection_name="knowledge_chunks",
    index_params=index_params,
)
```

这个操作的作用：根据已有的向量数据建立 ANN 索引。

注意：

- **Insert**：写入数据。
- **Flush**：推进数据持久化。
- **Create Index**：定义并建立索引。

它们不是同一个操作。

Milvus 还可以在后台自动管理数据段、索引构建和新写入数据的处理，因此不应该把它理解为每次插入都必须严格执行一次 Insert → Flush → Create Index。

### 8.4 Load：加载 Collection

索引创建完成后，还需要考虑 Collection 是否已经加载：

```python
client.load_collection(collection_name="knowledge_chunks")
```

Load 的主要作用是让 Collection 准备好供查询使用，Milvus 的查询服务需要相应的数据和索引资源处于可用状态。

因此不能把 Create Index 和 Load 混为一谈：

- **Create Index**：建立索引结构。
- **Load**：加载查询所需的数据和索引资源。

### 8.5 Search：执行向量查询

```python
results = client.search(
    collection_name="knowledge_chunks",
    data=[query_embedding],
    anns_field="embedding",
    search_params={
        "metric_type": "IP",
        "params": {"ef": 64},
    },
    limit=5,
    output_fields=["chunk_id", "content", "source"],
)
```

整个流程可以总结为：

1. **Insert**：写入向量和对应的业务数据。
2. **Flush**：推进数据持久化，数据段进入后续管理流程。
3. **Index Build**：构建 ANN 索引，具体执行由 Milvus 管理。
4. **Load Collection**：加载查询需要的数据和索引资源。
5. **Search**：根据 Query Vector 执行向量检索。

这里有两个容易忽略的地方：

**第一，索引不是查询的绝对前提。**

没有 ANN 索引时，Milvus 仍然可以根据 FLAT 等精确检索方式搜索。

**第二，数据可见性和索引就绪不是同一个概念。**

Growing Segment 中的数据也可以参与查询，查询时并不意味着所有数据都必须先变成已建好 ANN 索引的 Sealed Segment。

这也是为什么不能简单地认为：

```text
没有 Flush = 查不到数据
```

实际行为还涉及 Milvus 的一致性级别、数据段状态和查询加载状态。

---

## 9. Milvus 服务不可用时，RAGService 应如何报告错误？

这一点非常重要，因为它涉及项目从 Demo 向真正的工程化应用演进。

正常情况：

```text
用户问题
   |
   v
Embedding
   |
   v
Milvus Search
   |
   v
检索到相关文档
   |
   v
LLM 生成答案
```

但如果 Milvus 服务挂了呢？原因可能是：

- Milvus Server 没有启动。
- 网络连接失败。
- Collection 不存在。
- Collection 没有加载。
- 查询超时。
- 向量维度不匹配。

这时 RAGService 应该如何处理？

### 9.1 不要吞掉异常

错误示例：

```python
def retrieve(query):
    try:
        return milvus_client.search(...)
    except Exception:
        return []          # 危险：把失败伪装成"没找到"
```

这个写法存在很大的问题。假设 Milvus 服务不可用，结果是 `results = []`，调用者根本不知道发生了什么。

它可能认为：

```text
知识库中没有相关内容。
```

但真实情况是：

```text
知识库根本没有完成查询。
```

这两者有本质区别：

| 情况        | 含义           |
| --------- | ------------ |
| 检索成功，结果为空 | 确实没有找到相关文档   |
| 检索失败      | 无法确定是否存在相关文档 |

**不能把检索失败伪装成检索成功但无结果。**

### 9.2 使用自定义异常

建议在项目中定义一层业务异常：

```python
class VectorStoreError(Exception):
    """向量数据库相关错误。"""


class VectorStoreUnavailableError(VectorStoreError):
    """向量数据库不可用。"""


class VectorSearchError(VectorStoreError):
    """向量检索失败。"""
```

然后在 Milvus 适配层捕获底层异常：

```python
from pymilvus.exceptions import MilvusException


class MilvusVectorStore:
    def search(self, query_vector):
        try:
            return self.client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                anns_field="embedding",
                limit=5,
            )
        except MilvusException as exc:
            raise VectorSearchError("Milvus vector search failed") from exc
```

实际实现还需要根据 PyMilvus 版本处理连接错误、超时等异常，不能假设所有网络异常都一定属于 `MilvusException`。

这里有两个关键点：

**第一，底层异常转换为业务异常。**

RAGService 不需要了解 PyMilvus 的所有异常类型，它只需要知道 `VectorStoreError`。

**第二，使用 `raise ... from exc` 保留异常链。**

这样排查问题时，还能追溯最原始的异常原因。

### 9.3 RAGService 应该怎么处理？

```python
class RAGService:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm

    def answer(self, question: str):
        try:
            documents = self.retriever.retrieve(question)
        except VectorStoreError as exc:
            raise RAGServiceError("知识库检索服务暂时不可用") from exc

        if not documents:
            return "知识库中没有找到相关内容。"

        return self.llm.generate(question, documents)
```

这里的设计思想是：

```text
检索成功
    |
    +--- 有结果 ---> LLM 生成答案
    |
    +--- 无结果 ---> 返回无相关内容

检索失败
    |
    v
抛出业务异常
    |
    v
上层 API 处理错误
```

为什么不能在检索失败后直接调用 LLM？

因为这会导致模型在没有知识库证据的情况下生成答案。如果 RAG 系统承诺基于知识库回答问题，那么应该明确报告检索失败，而不是静默降级。

如果未来希望支持降级模式，也应该明确告诉用户：当前答案没有经过知识库检索。

### 9.4 API 层如何报告？

如果项目以后使用 FastAPI，可以在 API 层统一处理：

```python
from fastapi import HTTPException

try:
    result = rag_service.answer(question)
except RAGServiceError:
    raise HTTPException(
        status_code=503,
        detail="知识库检索服务暂时不可用",
    )
```

HTTP 503 表示 Service Unavailable。用户得到的响应类似：

```json
{
  "detail": "知识库检索服务暂时不可用"
}
```

> 不要直接把数据库连接字符串、内部地址、堆栈信息返回给用户。

### 9.5 还需要考虑哪些工程问题？

实际项目中，建议再考虑三个方面：

| 机制              | 作用                   |
| --------------- | -------------------- |
| Health Check    | 检查 Milvus 是否可用       |
| Retry           | 对暂时性故障进行有限次数重试       |
| Circuit Breaker | 服务持续故障时暂时停止请求，避免持续冲击 |

特别注意：

- 不要无限重试。
- 不要对所有异常都重试。
- Collection 不存在通常是配置或初始化错误，不应该盲目重试。
- 网络短暂中断可以考虑有限次数的重试。
- 应记录异常日志、耗时和请求关联 ID。

另外，建议区分应用的启动状态和就绪状态：

```text
应用进程启动成功  ≠  RAG 服务已经可以正常工作
```

如果 Milvus 是必需依赖，那么 Milvus 不可用时，应用可以启动，但应该报告尚未 Ready，避免把不可用的服务标记为正常。

---

## 10. 把这些知识串起来：完整架构

**完整的数据写入流程：**

```text
             文档导入
                |
                v
          Document Loader
                |
                v
          Text Splitter
                |
                v
          Chunk Documents
                |
                v
          Embedding Model
                |
                v
           Dense Vectors
                |
                v
          Milvus Collection
                |
        +-------+-------+
        |       |       |
      PK     Vector   Metadata
        |       |       |
        +-------+-------+
                |
                v
           ANN Index
```

**完整的查询流程：**

```text
用户问题
   |
   v
Embedding Model
   |
   v
Query Vector
   |
   v
Milvus Retriever
   |
   +--- Metadata Filter
   |
   +--- ANN Search
   |
   v
Top K Chunks
   |
   v
RAGService
   |
   v
Prompt Construction
   |
   v
LLM
   |
   v
最终答案
```

---

## 11. 这些知识在项目中应该对应什么代码？

结合现有的 LangChain 分层架构，建议 Milvus 相关代码这样组织：

```text
app/
├── core/
│   └── config.py
│
├── infrastructure/
│   └── vectorstores/
│       ├── milvus_store.py
│       └── milvus_schema.py
│
├── retrieval/
│   ├── retriever.py
│   └── models.py
│
├── services/
│   └── rag_service.py
│
└── exceptions/
    └── vector_store.py
```

各文件的职责：

| 文件                 | 职责                                        |
| ------------------ | ----------------------------------------- |
| `config.py`        | Milvus URI、Collection 名称、向量维度等配置          |
| `milvus_schema.py` | 定义 Collection 字段、主键和向量维度                  |
| `milvus_store.py`  | 封装 Milvus Client、Insert、Search、Index、Load |
| `retriever.py`     | 实现检索逻辑、Metadata Filter、结果转换               |
| `models.py`        | 定义统一的检索结果数据结构                             |
| `rag_service.py`   | 组织检索、Prompt 构建和 LLM 生成                    |
| `vector_store.py`  | 定义向量数据库相关业务异常                             |

这里有一个重要的架构原则：

> **RAGService 不应该直接依赖 Milvus SDK。**

不推荐：

```python
class RAGService:
    def __init__(self):
        self.client = MilvusClient(...)
```

更推荐：

```python
class RAGService:
    def __init__(self, retriever):
        self.retriever = retriever
```

由 Retriever 依赖 VectorStore，VectorStore 再依赖 Milvus SDK。

这样以后从 Milvus 换成 Qdrant、Weaviate，或者重新使用 FAISS，都不需要大规模修改 RAGService。

---

## 12. 整理成面试知识点

| 知识点                | 需要能够回答的问题                      |
| ------------------ | ------------------------------ |
| Collection         | 为什么向量数据库需要 Collection？         |
| Vector Dimension   | 为什么同一个 Collection 中的向量维度必须一致？  |
| Primary Key        | 数据库主键和业务 chunk_id 有什么区别？       |
| HNSW               | 为什么使用图结构进行近似最近邻搜索？             |
| IVF                | nlist 和 nprobe 分别是什么？          |
| Metric             | COSINE、IP、L2 有什么区别？            |
| Metadata Filter    | 如何结合业务条件缩小向量搜索范围？              |
| Client Lifecycle   | 为什么应该复用 Milvus Client？         |
| Insert / Flush     | 数据写入后如何持久化？                    |
| Index / Load       | 为什么建立索引和加载 Collection 是两个不同操作？ |
| Exception Handling | 为什么不能把检索失败当成空结果？               |

---

## 接下来重点理解的三个问题

1. **HNSW 和 IVF 的底层原理**，尤其是为什么它们可以减少搜索空间。
2. **Milvus 的 Growing Segment、Sealed Segment、Flush 和 Index Build 之间的关系。**
3. **如何通过统一的 VectorStore 接口隔离 FAISS 和 Milvus**，让 RAG 项目具备更好的可扩展性。

这三个问题比单纯记住 PyMilvus 的 API 更重要。尤其是第三个，它会直接影响后面整个 Agent 项目的架构设计。
