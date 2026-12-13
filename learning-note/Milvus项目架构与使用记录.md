# Milvus 项目架构与使用记录

> 记录分支：`refactor/langchain-clean-architecture`  
> 项目：Agent-learning（LangChain / LangGraph + RAG）  
> 主题：Milvus Standalone 部署、底层组件、项目接入方式与日常操作  
> 当前定位：在统一 VectorStore 抽象下，让 FAISS 和 Milvus 可以切换；Milvus 是真实服务端向量数据库，FAISS 继续作为本地对照后端。

---

## 1. 为什么项目需要 Milvus

项目已经具备文档加载、切分、Embedding、Dense Retrieval 和 Agent Tool 调用链路。最初 FAISS 可以满足本地向量检索，但它是嵌入 Python 进程的本地向量索引，不是独立运行的数据库服务。

引入 Milvus，主要是为了学习和验证服务化向量数据库的工程能力：

- 向量数据由独立 Milvus 服务管理，应用通过 SDK 访问。
- 数据、索引和元数据由 Milvus 的存储架构管理，不再只依赖本地 FAISS 文件。
- 可以学习 Collection、Schema、Segment、Flush、Index Build、Load 等数据库概念。
- 为后续更大规模数据、并发访问、ANN 索引和混合检索打基础。
- 通过统一接口保留 FAISS，方便对比结果和切换后端。

当前项目使用 Milvus Standalone 作为单机开发环境。它不是生产级分布式集群，但保留了 Milvus 的核心服务和存储组件，适合当前阶段学习。

## 2. Milvus 在项目中的整体架构

先看应用内部的调用关系：

```text
                         Agent
                           |
                     retrieve_information
                           |
                           v
                       RAGService
                           |
                      DenseRetriever
                           |
                VectorStoreDenseRetriever
                   /                 \
          EmbeddingModel          VectorStore
          encode_query                 |
                                      v
                              VectorStore Factory
                                      |
                          VECTOR_STORE_BACKEND
                             /              \
                           FAISS           Milvus
                                             |
                                       MilvusClient
                                             |
                                      localhost:19530
                                             |
                                      Milvus Server
```

这里有两个容易混淆的层次：

- `DenseRetriever` 是 RAG 查询层接口，处理原始文本 Query、Query Embedding、Top-K、分数阈值、Metadata Filter、统一结果和 RetrievalTrace。
- `VectorStore` 是向量数据访问层接口，处理已经生成的向量记录，提供 Add、Update、Delete、Search 等操作。

所以，RAGService 不应该直接依赖 Milvus SDK。上层只需要知道 DenseRetriever；存储后端由工厂根据配置选择。

### 2.1 离线构建数据流

```text
data/raw/knowledge/
        |
        v
load_and_split
        |
        v
Document / Chunk + 稳定 chunk_id
        |
        v
EmbeddingModel.encode_documents
        |
        v
VectorRecord
        |
        v
create_vector_store
        |
        +--------------------+
        |                    |
        v                    v
 FaissVectorStore      MilvusVectorStore
                             |
                       Milvus Collection
```

项目中的统一建库入口：

- `scripts/build_knowledge_base_langchain.py`：命令行参数入口。
- `app/rag/indexing.py`：共享的建库流水线，负责加载切分、Embedding、构造 VectorRecord、批量写入、Flush 和写入 manifest。
- `app/knowledge/pipeline.py`：文档加载与切分流水线。
- `app/knowledge/embeddings.py`：统一的 BGE Embedding 实现。
- `app/rag/vector_store.py`：VectorRecord、VectorSearchHit、VectorStore Protocol，以及 FAISS / Milvus 的具体实现。
- `app/rag/vector_store_factory.py`：按配置创建后端。

当前默认建库参数为 chunk_size=500、chunk_overlap=80、batch_size=64。当前 Embedding 模型为 `BAAI/bge-small-zh-v1.5`，输出维度为 512；文档向量和 Query 向量均执行 L2 Normalize。

### 2.2 在线检索数据流

```text
用户问题
   |
   v
Agent 调用 retrieve_information
   |
   v
RAGService
   |
   v
VectorStoreDenseRetriever.retrieve(query)
   |
   +--> EmbeddingModel.encode_query(query)
   |
   +--> VectorStore.search(query_vector, top_k)
   |          |
   |          +--> FAISS IndexFlatIP
   |          |
   |          +--> Milvus Collection Search
   |
   v
VectorSearchHit
   |
   v
映射为 ChunkRecord / RetrievalCandidate
   |
   v
分数阈值、Metadata Filter、Top-K
   |
   v
RetrievalResult + RetrievalTrace
   |
   v
Agent 组织检索结果并生成回答
```

特别注意：`VectorStore.search()` 返回的是存储层的原始向量命中，不负责 Query Embedding、RAG 分数阈值或 RetrievalTrace。这些策略由 `VectorStoreDenseRetriever` 统一处理。

---

## 3. Docker Compose 中 Milvus 的组件关系

项目使用根目录下的 `docker-compose.milvus.yml`，启动 Milvus Standalone 2.6.27。Compose 中有三个服务：

```text
                    Agent-learning
                          |
                     PyMilvus SDK
                          |
                    Milvus Standalone
                      /          \
                     v            v
                   etcd          MinIO
              元数据/协调信息    对象存储
                                  |
                          Milvus 数据文件
```

### 3.1 Milvus Standalone

配置中的服务名是 `standalone`，容器名是 `milvus-standalone`。

它是应用真正连接的数据库服务，负责 Collection 管理、向量写入、查询、索引相关操作等。项目连接地址：

```dotenv
MILVUS_URI=http://localhost:19530
```

其中 19530 是 SDK 连接使用的端口。Compose 将端口绑定到 `127.0.0.1`，意味着默认只允许本机访问。

### 3.2 etcd：元数据与协调信息

etcd 是分布式键值存储系统。Milvus 使用它保存和协调系统运行所需的元数据信息，例如 Collection、Segment、节点状态等相关元数据。

可以先简单理解为：Milvus 需要知道数据库里有哪些集合、数据段和系统资源状态，这类管理信息由 etcd 协助维护。

etcd 不是用来保存每条 Chunk 的原始文本或向量主体数据的。

### 3.3 MinIO：对象存储

MinIO 提供 S3 兼容的对象存储能力。Milvus 将需要持久化的数据文件、索引文件等存放在对象存储中。

在当前 Compose 中，MinIO 服务地址由容器网络内部的 `minio:9000` 提供。注意，这个地址是容器之间访问使用的，不是 Agent 项目连接 Milvus 的地址。

### 3.4 为什么三个服务要分开

它们职责不同：

| 组件 | 主要职责 | 类比理解 |
|---|---|---|
| Milvus Standalone | 接收请求、管理 Collection、向量检索 | 数据库服务入口 |
| etcd | 元数据和协调信息 | 管理目录/状态信息 |
| MinIO | 持久化对象数据和索引文件 | 数据文件仓库 |

因此，项目启动 Milvus 时，不能只启动 Milvus 容器而忽略 etcd 和 MinIO。Compose 的 `depends_on` 与 healthcheck 会确保 etcd、MinIO 健康后再启动 Standalone。

### 3.5 数据究竟存在哪里

Compose 使用宿主机目录绑定挂载：

| 宿主机目录 | 容器内目录 | 内容 |
|---|---|---|
| `./volumes/etcd` | `/etcd` | etcd 持久化数据 |
| `./volumes/minio` | `/minio_data` | MinIO 对象数据 |
| `./volumes/milvus` | `/var/lib/milvus` | Milvus 本地运行数据 |

所以，Milvus 数据不只是存放在容器可写层里，而是通过挂载保存在项目目录下的 `volumes/` 中。容器删除、重建后，只要这些宿主机目录还在，数据就可以继续使用。

这些目录属于运行时数据，不应该当作普通源码提交到 Git。

---

## 4. Docker 的几个概念，以及 stop / down 的区别

Docker 可以理解为容器运行平台：镜像是创建容器的模板，容器是镜像启动后的运行实例。Docker Compose 则用一个 YAML 文件描述多个容器及其网络、挂载、依赖和健康检查关系。

本项目中：

- Image：例如 `milvusdb/milvus:v2.6.27`。
- Container：例如 `milvus-standalone`。
- Volume / Bind Mount：把宿主机数据目录挂载到容器内。
- Compose：统一管理 standalone、etcd、minio 三个服务。

### 4.1 启动服务

在项目根目录执行：

```bash
docker compose -f docker-compose.milvus.yml up -d
docker compose -f docker-compose.milvus.yml ps
```

`up -d` 会创建（如果不存在）并启动服务，`-d` 表示后台运行。

查看 Milvus 日志：

```bash
docker compose -f docker-compose.milvus.yml logs -f standalone
```

### 4.2 stop：停止但保留容器

```bash
docker compose -f docker-compose.milvus.yml stop
```

- 停止容器进程。
- 容器仍然存在。
- 数据目录仍然存在。
- 下次可以用 `start` 直接启动原容器。

适合暂时不用 Milvus，但之后还要继续使用的情况。

### 4.3 start：启动已经存在的容器

```bash
docker compose -f docker-compose.milvus.yml start
```

它启动之前通过 stop 停止的容器，不负责创建不存在的容器。

### 4.4 down：删除容器和 Compose 网络

```bash
docker compose -f docker-compose.milvus.yml down
```

- 停止并删除 Compose 创建的容器。
- 删除 Compose 网络。
- 不会删除本项目绑定挂载的 `volumes/etcd`、`volumes/minio`、`volumes/milvus` 目录。

下次执行 `up -d` 时，Docker Compose 会重新创建容器，但会重新挂载原来的数据目录，所以通常不需要重新导入知识库。

### 4.5 restart：重启服务

```bash
docker compose -f docker-compose.milvus.yml restart standalone
```

重启指定服务。项目的持久化 Smoke Test 就是先写入数据，再重启 Standalone，然后重新查询原来的数据。

### 4.6 不要误用 down -v 或删除 volumes

```bash
# 谨慎执行：会删除 Compose 管理的命名卷
docker compose -f docker-compose.milvus.yml down -v
```

当前 Compose 的主要数据使用宿主机目录绑定挂载，`down -v` 不等于删除这些目录；但手动删除 `volumes/` 肯定会破坏本地持久化数据。不要把清理容器和清空数据库混为一谈。

**日常建议：** 暂时不用用 `stop`，之后用 `start`；需要彻底重建容器但保留数据用 `down` 后再 `up -d`；只有明确要清空本地数据时，才考虑删除对应的数据目录。

---

## 5. Collection、Schema 和项目的数据结构

Milvus 的 Collection 可以先理解为关系型数据库中的一张表，但它额外支持向量字段和向量索引。

当前项目正式集合默认名为：

```dotenv
MILVUS_COLLECTION_NAME=knowledge_chunks
```

当前 `MilvusVectorStore` 创建 Collection 时使用固定 Schema，核心字段如下：

| 字段 | 类型 | 含义 |
|---|---|---|
| `chunk_id` | VARCHAR，Primary Key | Chunk 的稳定业务 ID |
| `document_id` | VARCHAR | 原始文档 ID |
| `document_version_id` | VARCHAR | 文档版本 ID |
| `content` | VARCHAR | Chunk 文本 |
| `embedding` | FLOAT_VECTOR | 512 维稠密向量 |
| `source` | VARCHAR | 来源文件 |
| `chunk_index` | INT64 | Chunk 在文档中的序号 |
| `page` | INT64，可空 | 页码 |
| `section_path` | VARCHAR，可空 | Markdown 标题路径 |
| `parent_chunk_id` | VARCHAR，可空 | 父 Chunk ID |
| `root_chunk_id` | VARCHAR，可空 | 根 Chunk ID |
| `chunk_level` | INT64 | Chunk 层级 |
| `content_hash` | VARCHAR | 内容哈希 |
| `metadata` | JSON | 其他元数据 |

### 5.1 为什么使用 chunk_id 作为主键

项目的 `VectorRecord.id` 对应 Milvus 的 `chunk_id`，而不是让 Milvus 每次自动生成一个随机业务 ID。

这样做的好处：

- 同一个 Chunk 在建库、检索、评估和日志中可以使用同一个 ID。
- Update / Delete 可以根据稳定的业务 ID 定位记录。
- FAISS 和 Milvus 两个后端可以使用相同的 ID。
- 检索结果可以映射回统一的 `ChunkRecord`。

### 5.2 为什么 embedding 维度固定

当前 BGE 模型输出 512 维，因此 Collection 的 `embedding` 字段定义为 512 维。

同一个 Collection 中的向量维度必须一致。更换 Embedding 模型时，即使新模型输出维度仍然是 512，也不能默认认为向量空间兼容；通常需要重新生成全部文档向量并重建索引。

项目构造 MilvusVectorStore 时会检查已有 Collection 的 embedding 维度，避免模型维度和 Collection Schema 不匹配时继续运行。

### 5.3 Collection 已经存在会怎样

当前实现不是每次运行都无条件创建一个同名 Collection：

1. 先调用 `has_collection` 检查集合是否存在。
2. 不存在：根据当前 Schema 创建 Collection 和向量索引。
3. 已存在：检查已有 Schema 的向量字段和维度。
4. 维度不匹配：尽早报错，不会自动迁移旧 Schema。
5. 校验通过：加载 Collection，供后续检索使用。

因此，重复运行程序不会因为同名 Collection 已存在就再创建一份同名集合；它会复用现有集合。注意，复用集合不等于自动清空或自动更新里面的全部数据。

---

## 6. FLAT、IP 与当前项目的检索配置

当前 Milvus Collection 使用：

- Index Type：`FLAT`
- Metric Type：`IP`
- Embedding：BGE-small-zh-v1.5
- Dimension：512
- Document / Query：L2 Normalize

### 6.1 为什么先用 FLAT

FLAT 是精确检索：查询时对集合中的向量逐一计算距离/相似度，再选出 Top-K。

优点是结果准确、机制简单，适合作为当前 FAISS / Milvus 对照实验的基线。缺点是数据量增大时，查询计算量也会随之增加。

HNSW、IVF 等 ANN 索引通过图结构或聚类分区减少搜索范围，以一定程度的近似性换取速度。当前阶段先固定 FLAT，避免在验证存储后端时同时引入索引参数变量。

### 6.2 为什么使用 IP

IP 是 Inner Product（内积），越大越相似。由于当前文档向量和 Query 向量都做了 L2 Normalize，IP 与 Cosine Similarity 的排序等价：

[
operatorname{Cosine}(A,B)=Acdot B
]

对归一化向量，L2 距离也会给出相同的近邻排序。因此当前用 IP 作为简单、可解释的基线。

注意：如果未来切换为 L2，分数方向会变成越小越好。项目的 `VectorSearchHit` / `RetrievalCandidate` 会携带 `score_metric` 和 `score_direction`，上层不能把不同 Metric 的原始分数直接混在一起比较。

---

## 7. Milvus 的数据写入、Segment、Flush 和 Index

理解下面这条生命周期，有助于理解为什么写入成功后还要考虑 Flush 和索引状态：

```text
VectorRecord
    |
    v
Milvus Insert / Upsert
    |
    v
Growing Segment（仍可接收写入）
    |
    v
Flush / 后台数据管理
    |
    v
Sealed Segment（不再接收新写入）
    |
    v
Index Build（构建向量索引）
    |
    v
Load / Search
```

这是概念化流程。Milvus 内部还涉及 WAL、DataNode、QueryNode、对象存储和后台调度等机制，实际状态转换由 Milvus 管理，不应理解为每次 Insert 都由应用手动逐步执行。

- **Growing Segment**：正在接收数据的 Segment。
- **Sealed Segment**：停止写入、进入后续整理和索引处理阶段的 Segment。
- **Flush**：推动数据持久化，使写入数据进入后续可查询的数据管理流程。
- **Index Build**：为向量字段构建索引结构。
- **Load Collection**：将 Collection 加载到查询服务可用状态。

几个容易混淆的结论：

1. Insert / Upsert 成功，不代表向量索引已经构建完成。
2. Flush 不等于创建 ANN 索引。
3. Index Build 不等于 Load。
4. 查询前需要确保 Collection 已加载。
5. 实际的 Segment 封存、索引构建和后台调度由 Milvus 自动管理；应用通常通过 SDK 执行写入、必要的 Flush 和查询。

当前项目创建 Collection 时指定 FLAT 索引；批量建库完成后调用一次 Flush，而不是每写入一条记录就 Flush。

---

## 8. 项目中的增删改查接口

`VectorStore` Protocol 统一定义：

| 方法 | 作用 | Milvus 对应行为 |
|---|---|---|
| `add(records)` | 新增向量记录 | Insert |
| `update(records)` | 更新指定 ID 的记录 | Upsert |
| `delete(ids)` | 按稳定 ID 删除记录 | Delete |
| `search(query_vector, top_k)` | 原始向量搜索 | Search |
| `reset()` | 清空当前集合中的记录 | 按条件删除记录 |
| `flush()` | 刷新待处理写入 | Flush |
| `close()` | 关闭客户端 | Client close |

### 8.1 add 与 update 的区别

- `add`：用于新增记录，重复 ID 应视为冲突。
- `update`：用于更新已有记录；当前 Milvus 实现使用 Upsert 语义。
- `delete`：根据 Chunk ID 删除指定记录。
- `search`：输入已经算好的 Query Vector，返回原始命中和分数。

需要注意：`VectorStore.search` 不接收自然语言 Query；自然语言到向量的转换属于 Retriever / Embedding 层。

### 8.2 当前建库脚本是全量重建

执行：

```bash
uv run python -m scripts.build_knowledge_base_langchain --backend milvus
```

脚本最终调用 `build_knowledge_base(..., reset=True)`。当前流程是：

1. 先加载文档、切分并生成全部 Embedding。
2. Embedding 完成后创建 VectorStore。
3. `reset=True` 时清空目标 Collection 中已有记录。
4. 分批写入新 VectorRecord。
5. 所有 batch 写入完成后 Flush 一次。
6. 写出本次索引的 manifest。

因此，**重新执行正式建库命令会全量重建目标 Collection 的记录**，不是只把新增文件追加进去。它可以同步删除已经从源目录移除的文件对应 Chunk，但重建前要确认目标 Collection 配置正确。

### 8.3 新增、修改、删除知识文件应该怎么做

当前已经具备底层 VectorStore 的 Add / Update / Delete 能力，但命令行建库入口仍然是全量重建模式，尚不能把它描述成完整的增量同步工具。

增量更新未来应当以稳定的 `document_id`、`document_version_id`、`chunk_id` 和 `content_hash` 为依据：

- 新文件：加载、切分、生成 Chunk ID 和 Embedding，再 Add。
- 文件修改：识别新旧版本差异，对变化的 Chunk 执行 Upsert，并清理旧版本不再存在的 Chunk。
- 文件删除：根据 document_id / document_version_id 找出关联 Chunk ID，再 Delete。

不能只删除文件对应的向量而不维护文档版本和 Chunk 身份关系，否则容易留下孤儿记录或误删其他版本数据。

---

## 9. 项目如何启动和使用 Milvus

以下命令均在项目根目录执行。

### 9.1 安装 Milvus 可选依赖

项目没有把 PyMilvus 设为所有环境的强制依赖，而是放在可选依赖组中：

```bash
uv sync --extra milvus
```

对应 `pyproject.toml`：

```toml
[project.optional-dependencies]
milvus = [
    "pymilvus>=2.6.0,<3.0.0",
]
```

### 9.2 启动 Docker 服务

```bash
docker compose -f docker-compose.milvus.yml up -d
docker compose -f docker-compose.milvus.yml ps
```

确认 etcd、minio、standalone 均正常运行，再进行下一步。

### 9.3 配置 .env

```dotenv
VECTOR_STORE_BACKEND=milvus
MILVUS_URI=http://localhost:19530
MILVUS_COLLECTION_NAME=knowledge_chunks
MILVUS_METRIC_TYPE=IP
```

这些变量由 `app/config.py` 中的 Settings 读取。切换回 FAISS 时，将 `VECTOR_STORE_BACKEND` 改为 `faiss` 即可。

### 9.4 先做 Smoke Test

项目提供 `scripts/milvus_smoke.py`，使用独立的 `knowledge_chunks_smoke` 集合和 3 维测试向量，不会清空正式知识库。

```bash
# 写入两条测试向量并 Flush
uv run python -m scripts.milvus_smoke --mode write

# 查询测试向量
uv run python -m scripts.milvus_smoke --mode verify
```

验证持久化：

```bash
# 先确保已经执行过 write
docker compose -f docker-compose.milvus.yml restart standalone

# 重启后再次查询原来的固定 ID
uv run python -m scripts.milvus_smoke --mode verify
```

重启后仍能命中原来的固定 ID，才说明这次 Smoke Test 验证了数据持久化。

### 9.5 构建正式知识库

确认 `.env` 中 backend 为 milvus 后：

```bash
uv run python -m scripts.build_knowledge_base_langchain --backend milvus
```

也可以显式指定源目录和切分参数：

```bash
uv run python -m scripts.build_knowledge_base_langchain \
  --backend milvus \
  --source-dir data/raw/knowledge \
  --chunk-size 500 \
  --chunk-overlap 80 \
  --batch-size 64
```

### 9.6 执行检索评估

```bash
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5
```

评估通过项目统一的 DenseRetriever Adapter 使用当前配置的后端，不需要为 Milvus 另写一套 RAG 查询逻辑。

### 9.7 切换回 FAISS

```bash
uv run python -m scripts.build_knowledge_base_langchain --backend faiss
```

或者将 `.env` 中的 `VECTOR_STORE_BACKEND` 改成 `faiss`。FAISS 和 Milvus 的数据分别存放，不会因为切换配置就自动互相复制数据；切换后应确保目标后端已经构建过对应知识库。

---

## 10. 常见问题

### Q1：每次启动 Agent 前都必须先启动 Docker 吗？

如果 `VECTOR_STORE_BACKEND=milvus`，并且 Agent 需要访问 Milvus，那么 Milvus 服务必须处于运行状态。可以在开发期间一直让 Docker 后台运行，不需要每次启动 Agent 都重新创建容器。

如果当前使用 FAISS，则不需要启动 Milvus Docker 服务。

### Q2：我关闭 Docker 后还能查询吗？

如果只是停止 Milvus 服务，Agent 就无法通过 `localhost:19530` 访问 Milvus，因此不能正常进行 Milvus 检索。但数据仍然保留在宿主机挂载目录中。重新启动服务后可以继续查询。

### Q3：我执行 down 后，下次还要重新创建 Collection 吗？

`down` 删除容器，不删除当前绑定挂载的数据目录。重新 `up -d` 后，Milvus 会从原来的持久化数据恢复 Collection 和记录，不需要因为容器重建就重新导入知识库。

### Q4：Collection 已存在，再执行建库会发生什么？

构造 `MilvusVectorStore` 时会先检查 Collection 是否存在；存在则校验维度并加载，不会重复创建同名 Collection。

但建库脚本默认 `reset=True`，因此后续会清空该 Collection 中的记录并重新写入。**“复用已有 Collection”与“保留已有记录”是两件不同的事。**

### Q5：Milvus 的数据是不是保存在 Docker 容器里？

容器提供运行环境，数据通过 Compose 的 bind mount 保存到项目根目录的 `volumes/`。不要随意删除该目录。

### Q6：为什么当前先用 FLAT，而不是 HNSW / IVF？

当前目标是验证真实 Milvus 服务、Collection Schema、写入、检索、更新、删除和持久化，并与 FAISS 的精确检索基线对照。先使用 FLAT 可以减少变量。等基线稳定后，再比较 HNSW / IVF 的召回率、延迟、内存和建索引开销。

### Q7：Milvus 和 FAISS 的分数可以直接比较吗？

不能无条件比较。必须保证相同 Embedding 模型、Query Instruction、向量归一化方式、Metric 和语料版本。当前两边都使用归一化向量和 IP，适合做 Top-K ID 排序对照；分数仍应结合具体后端语义解释。

---

## 11. 当前项目进度与已完成边界

截至本记录，项目已经完成：

- [x] Docker Compose 部署 Milvus Standalone，并拆分 etcd、MinIO、Milvus 的职责。
- [x] Milvus 数据目录使用宿主机挂载，具备容器重建后的持久化基础。
- [x] 使用可选依赖 `uv sync --extra milvus` 管理 PyMilvus。
- [x] 定义统一 `VectorStore` Protocol 和 `VectorRecord` / `VectorSearchHit` 数据契约。
- [x] 实现 FAISS / Milvus 两套 VectorStore Adapter。
- [x] 通过统一工厂选择后端，建库与在线检索使用同一套 VectorStore 抽象。
- [x] Milvus Collection 使用稳定 chunk_id 主键，包含向量、文本和检索元数据。
- [x] 当前 Milvus 索引使用 FLAT + IP，作为精确检索基线。
- [x] 提供独立 Smoke Test，验证写入、查询和重启持久化。
- [x] 提供 FAISS / Milvus 对照脚本与检索评估入口。

当前实现边界：

- 正式建库命令仍以全量重建为主，不是完整的文件级增量同步工具。
- 目前以 Dense Retrieval 为主，还没有接入 BM25 / Hybrid Search。
- Metadata Filter 当前由统一 Retriever 层做结果侧过滤，并通过扩大候选窗口缓解过滤后数量不足；还不是 Milvus 原生表达式的完整前置过滤实现。
- 当前使用 FLAT 精确检索，尚未针对本项目数据系统调优 HNSW / IVF。
- 单机 Standalone 用于学习和开发，不能等同于生产级高可用集群。

## 12. 下一步建议

建议按下面顺序继续，而不是同时改动太多层：

1. **补齐数据管理能力**：设计 document 级别的新增、修改、删除和版本替换流程，保证 Chunk ID 与向量记录一致。
2. **完善 Metadata Filter**：考虑将 Filter 下推到 VectorStore，让 Milvus 能在向量搜索阶段执行过滤，并保留 FAISS 兼容语义。
3. **建立稳定检索基线**：扩充人工标注评估集，固定语料、Embedding、Top-K 和 Metric。
4. **研究 ANN 索引**：在同一数据集上对比 FLAT、HNSW、IVF 的 Recall@K、Latency、索引构建时间和内存占用。
5. **实现 BM25 / Hybrid Search**：在 Dense 检索基线稳定后，再加入稀疏检索和融合策略。

---

## 13. 关键文件索引

| 文件 | 职责 |
|---|---|
| `docker-compose.milvus.yml` | 定义 Milvus Standalone、etcd、MinIO 及数据挂载 |
| `app/config.py` | 读取 VectorStore 后端和 Milvus 连接配置 |
| `app/rag/vector_store.py` | VectorStore Protocol、数据契约和 FAISS / Milvus 实现 |
| `app/rag/vector_store_factory.py` | 按配置创建 VectorStore |
| `app/rag/vector_store_retriever.py` | 将 VectorStore 原始命中转换为统一 RAG 检索结果 |
| `app/rag/factory.py` | 创建在线 DenseRetriever |
| `app/rag/indexing.py` | 统一的知识库构建、批量写入与 Flush |
| `scripts/build_knowledge_base_langchain.py` | 正式建库命令行入口 |
| `scripts/milvus_smoke.py` | 真实 Milvus 写入、查询和持久化 Smoke Test |
| `scripts/compare_faiss_milvus.py` | FAISS / Milvus Top-K 对照 |
| `scripts/evaluate_retrieval.py` | 离线检索评估 |

相关学习记录：

- [统一 VectorStore 接口](统一VectorStore接口.md)
- [阶段 2.4：真实 Milvus 集成验证](阶段2.4真实Milvus集成验证.md)
- [Milvus 核心知识](Milvus核心知识.md)
