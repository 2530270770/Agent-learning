# 三级 Chunk 数据契约与 Hierarchical Splitter

## 目标

把现有扁平切分升级为有明确父子关系的三级 Chunk，为后续 Parent Store 和 Auto-merging 提供稳定的数据结构。本阶段只负责数据模型和切分，不连接 PostgreSQL、Redis 或 Milvus，也不改变现有索引构建入口。

## 层级定义

| 层级 | 名称 | 作用 | 后续存储建议 |
|---|---|---|---|
| L1 | Document Chunk | 整个加载单元的根节点；提供完整文档边界 | PostgreSQL |
| L2 | Parent Chunk | 章节或较大的上下文片段；作为 L3 的父节点 | PostgreSQL |
| L3 | Leaf Chunk | 较小的检索单元；Dense / BM25 实际召回对象 | Milvus |

当前 PDF Loader 按页生成 `KnowledgeDocument`，因此当前实现的 L1 是「每个加载单元」；对 PDF 来说就是每页一个根节点。后续如果需要 PDF 整份文档作为 L1，需要先调整 Loader 的文档聚合模型。

## ChunkNode 数据契约

实现位置：`app/knowledge/chunk_models.py`

| 字段 | 类型 | 含义 |
|---|---|---|
| `chunk_id` | str | 当前节点稳定 ID |
| `document_id` | str | 逻辑文档 ID，跨版本保持稳定 |
| `document_version_id` | str | 文档内容版本 ID |
| `content` | str | 当前层级的文本内容 |
| `source` | str | 原始文件来源 |
| `chunk_level` | 1 / 2 / 3 | L1、L2、L3 |
| `chunk_index` | int | 当前层级/父节点范围内的顺序索引 |
| `content_hash` | str | 当前 Chunk 内容 SHA-256 |
| `chunker_version` | str | 切分策略和参数版本 |
| `parent_chunk_id` | str? | 父节点 ID；L1 为空，L2 指向 L1，L3 指向 L2 |
| `root_chunk_id` | str | 所属 L1 根节点 ID |
| `page` | int? | PDF 页码 |
| `section_path` | str? | Markdown 标题路径 |
| `tenant_id` / `user_id` / `owner_id` | str? | 可选的权限范围字段 |
| `knowledge_base_id` | str? | 所属知识库 |
| `acl_tags` | tuple[str, ...] | ACL 标签 |
| `metadata` | dict | 原始来源元数据及兼容字段 |

关键约束：

1. L1 的 `parent_chunk_id=None`，且 `root_chunk_id == chunk_id`。
2. L2 的 `parent_chunk_id` 指向 L1，`root_chunk_id` 指向同一个 L1。
3. L3 的 `parent_chunk_id` 指向 L2，`root_chunk_id` 仍指向 L1。
4. 三层共享 `document_id` 和 `document_version_id`。
5. ID 基于版本、层级、父节点、顺序和内容 Hash 生成；同一输入与参数重复运行会得到相同 ID。
6. 修改文档内容会改变版本 ID 和 Chunk ID；调整切分参数会改变 L2/L3 ID，但 L1 根 ID 不依赖切分参数。

权限字段现在只是随 Chunk 传递，并不代表认证/授权已经实现。后续 Parent Store 查询必须再次使用相同 Tenant、User/Owner、Knowledge Base 和 ACL 条件，不能只依赖 Milvus 侧过滤。

## HierarchicalSplitter

实现位置：`app/knowledge/hierarchical_splitter.py`

默认参数：

- `parent_chunk_size=2000`（Token）
- `leaf_chunk_size=800`（Token）
- `leaf_chunk_overlap=100`（Token）
- 使用 `BAAI/bge-small-zh-v1.5` 对应的 Tokenizer 计长，与当前 Dense Embedding 模型保持一致；不再使用 Python `len()` 统计字符数。
- L2/L3 的章节路径前缀也计入长度预算，避免附加章节文本导致 Chunk 超长。

当前 Dense 模型 `BAAI/bge-small-zh-v1.5` 的最大输入长度为 512 Token，800-Token 的 L3 在 Dense 编码时会发生截断；BM25 与 Reranker 仍使用完整文本。该默认值来自当前医疗语料的检索评估，后续应结合目标 Embedding 模型的上下文长度继续调整。

处理流程：

```text
KnowledgeDocument
       |
       v
  L1 Document Root
       |
       v
Markdown section-aware split
       |
       v
  L2 Parent Chunks
       |
       v
RecursiveCharacterTextSplitter
       |
       v
  L3 Leaf Chunks
```

输出顺序是先 L1，再 L2，最后 L3，便于后续分层持久化。Markdown 继续沿用现有标题路径解析；非 Markdown 文档按整体内容切分。每个 L3 都带有 `parent_chunk_id`、`root_chunk_id` 和 `section_path`。

调用示例：

```python
from app.knowledge.hierarchical_splitter import HierarchicalSplitter
from app.knowledge.loader import load_documents

documents = load_documents("data/raw/knowledge")
nodes = HierarchicalSplitter(
    parent_chunk_size=2000,
    leaf_chunk_size=800,
    leaf_chunk_overlap=100,
).split_documents(documents)

roots = [node for node in nodes if node.chunk_level == 1]
parents = [node for node in nodes if node.chunk_level == 2]
leaves = [node for node in nodes if node.chunk_level == 3]
```

也可以使用函数入口 `split_documents_hierarchical(...)`。

## 与现有 Pipeline 的关系

本次保留：

- `app/knowledge/splitter.py::split_documents`
- `app/knowledge/pipeline.py::load_and_split`
- `app/rag/factory.py::build_knowledge_base`

所以当前执行知识库构建命令时，仍然走旧的扁平 Chunk 流程，Milvus 里的数据不会因为本次提交自动变成 L3，也不会产生 PostgreSQL Parent 数据。

这是有意的分阶段迁移：先定义并测试数据契约，再实现 Parent Store 和分层索引写入，最后切换检索与 Auto-merging，避免在没有父块存储能力时就让线上检索返回无法恢复上下文的 L3 ID。

## 测试

新增 `tests/test_hierarchical_splitter.py`，覆盖：

- L1/L2/L3 父子关系。
- Markdown section metadata。
- Tenant / Owner / Knowledge Base / ACL 字段传递。
- 重复运行 ID 稳定性。
- 文档内容变化后的版本和 Chunk ID 变化。
- 非法层级关系和切分参数校验。

运行：

```powershell
uv run pytest tests/test_hierarchical_splitter.py -q
uv run pytest tests/test_knowledge.py tests/test_document_pipeline.py -q
uv run ruff check app/knowledge/chunk_models.py app/knowledge/hierarchical_splitter.py tests/test_hierarchical_splitter.py
uv run ruff format --check app/knowledge/chunk_models.py app/knowledge/hierarchical_splitter.py tests/test_hierarchical_splitter.py
```

注意：本次提交没有在远程 GitHub 环境中执行 pytest；请在本地项目环境运行以上命令完成验证。
