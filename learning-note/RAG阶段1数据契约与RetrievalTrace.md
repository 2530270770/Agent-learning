# Sprint 1：稳定数据契约与 Retrieval Trace

## 本阶段解决的问题

旧版 Dense Retriever 返回 `list[dict]`。它能承载正文、来源和 score，但无法明确区分：

- 文档的逻辑身份（document_id）。
- 文档内容的具体版本（document_version_id）。
- 某一版本中的 Chunk 身份（chunk_id）。
- 某个检索器给 Chunk 的原始分数和排名。
- 候选被阈值过滤的原因，以及最终返回了哪些候选。

Sprint 1 不改变 Dense 检索算法。它把数据边界先固定下来，为后续 BM25、RRF、Reranker 和 Evidence 引用建立共同语言。

## 数据模型

`ChunkRecord` 描述知识库中的内容单元。它不包含检索排名或检索分数。

`RetrievalCandidate` 描述一次检索过程中的候选项。它引用一个 ChunkRecord，并单独保存 retriever、rank、raw_score、dense_rank、sparse_rank、rrf_score 和 rerank_score。不同阶段的分数不会互相覆盖，也不应跨检索器直接比较。

`RetrievalTrace` 记录一次检索的过程摘要，包括 query、retrieval_mode、候选数量、返回数量、过滤数量、耗时、候选身份/排名/原始分数和过滤原因。Trace 不复制 Chunk 正文，也不保存 Provider 原始响应。

`RetrievalResult` 将结构化候选与 Trace 组合起来。只有在 Agent Prompt 格式化或现有评估指标需要兼容字典时，才通过 `to_legacy_dicts()` / `to_legacy_dict()` 做显式投影。

## 身份生成规则

新构建的索引使用以下规则：

- `document_id`：对知识库根目录下的相对路径做 SHA-256，表示逻辑文档身份。
- `document_version_id`：对原始文件字节做 SHA-256，表示文档内容版本。
- `content_hash`：对 Chunk 正文做 SHA-256。
- `chunk_id`：组合 document_version_id、chunker_version、chunk_index、page、section 和 content_hash 后做 SHA-256。

因此，原文件内容变化时 document_id 保持不变，但 document_version_id 和 chunk_id 改变；相同文件、相同切分配置重复构建时，Chunk ID 保持稳定。不要仅用正文 hash 作为 Chunk ID，因为不同文档可能出现相同正文。

旧 FAISS 索引没有上述身份字段。为保持兼容，读取旧索引时会生成带 `legacyver_` 前缀的确定性版本身份。这只是迁移期身份，不等同于原始文件内容版本。重建知识库后才会获得基于源文件 SHA-256 的正式版本身份。

## 当前数据流

```text
源文件
  |
  v
load_and_split
  |  document_id / document_version_id / chunk_id / content_hash
  v
LangChain Document
  |
  v
FAISS similarity_search_with_score
  |
  v
ChunkRecord
  |
  v
RetrievalCandidate[]
  |  保留原始 rank 和 raw_score
  v
RetrievalResult + RetrievalTrace
  |                         |
  |                         +--> 可观测：候选数、过滤原因、耗时
  |
  +--> RAGService.retrieve_context
         |
         v
      兼容字典投影 -> Token Budget -> Agent 可见文本
```

离线 Evaluation 也从 RetrievalResult.candidates 读取结构化候选，再在指标边界投影为现有指标函数使用的字段；它不从 Prompt 字符串反向解析检索结果。

## 本阶段边界与下一步

- 只实现 Dense Trace；Hybrid、RRF、Reranker 字段先作为契约预留。
- FAISS 原始 score 仍是归一化向量的 Inner Product，不是概率或置信度。
- Provider/FAISS 异常继续向上抛出，不伪装成空结果。
- Trace 当前记录完整 query；若未来处理敏感查询，需要在 Trace 边界加入脱敏策略。
- 修改身份生成规则或 chunker 版本时，应重建 FAISS 索引并更新 manifest。

验收重点：Chunk 身份可重复生成；源文件内容变化会产生新版本；候选保留 Dense 原始排名和分数；Trace 能解释过滤过程且不含正文；Agent Tool 仍只收到格式化上下文。
