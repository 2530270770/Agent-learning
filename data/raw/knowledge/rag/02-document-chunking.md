# RAG 文档解析与 Chunking

## 1. 为什么需要 Chunk

Embedding 模型通常有输入长度限制。即使长文档能够整体编码，整篇文档向量也可能把多个主题压缩到一个表示中，降低检索的定位能力。因此 RAG 通常先把文档切成较小的语义单元，再分别建立索引。

Chunk 不应只是任意长度的字符串。一个可维护的 Chunk 至少应关联：

- document_id：逻辑文档身份。
- document_version：文档版本。
- chunk_id：Chunk 稳定身份。
- source：原始文件路径或 URL。
- section_path：标题层级路径。
- content：实际文本。
- chunk_index：文档内顺序。
- 其他业务 Metadata：例如语言、知识库、租户或更新时间。

## 2. 常见切分策略

### 固定长度切分

按字符或 Token 数切分，简单、吞吐稳定，但可能在句子或段落中间截断。

### 固定长度 + Overlap

相邻 Chunk 保留一部分重叠文本。Overlap 能缓解边界信息丢失，但会增加索引体积和重复召回。

### Recursive Character Splitting

按一组分隔符递归尝试切分，例如先按章节/段落，再按换行、句子，最后才按字符长度切分。它通常比直接按固定字符数截断更能保留自然结构。

### Markdown 标题感知切分

识别 #、##、### 等标题，将标题路径作为 Metadata，并尽量在章节边界切分。这样即使正文 Chunk 不包含标题，也可以通过 section_path 还原上下文。

### 语义切分

根据相邻句子的语义变化决定边界。语义切分可能提高主题完整性，但需要额外模型计算，阈值和模型选择也会影响结果。

## 3. Chunk Size 与 Overlap 的权衡

- Chunk 太小：上下文不足，定义和解释可能被拆开；召回结果更碎。
- Chunk 太大：一个 Chunk 可能包含多个主题，向量表示变得模糊；Context Token 消耗更高。
- Overlap 太小：边界处的指代或步骤容易断裂。
- Overlap 太大：重复内容增加，索引膨胀，检索结果可能被重复片段占据。

不存在对所有语料都最优的固定参数。应以真实 Query 的 Recall@K、MRR、上下文长度和延迟进行实验。

## 4. 父子 Chunk 思路

一种常见方案是索引较小的 Child Chunk，召回后再根据 parent_id 获取更大的 Parent Chunk。Child 提供精确定位，Parent 提供回答所需的上下文。Parent 内容可以放在关系数据库或文档存储中，向量库只承担候选检索。

## 5. 解析质量注意事项

- PDF 需要检查双栏顺序、页眉页脚、表格和扫描件 OCR。
- 代码文档应尽量保留代码块边界和语言标识。
- Markdown 应保留标题路径和列表结构。
- 文档清洗不应删除对检索有意义的产品名、命令、错误码和版本号。
- 文件更新后应考虑 Document Version 与 Chunk ID 的变化策略。

## 参考资料

- LangChain Text Splitters：https://docs.langchain.com/oss/python/integrations/splitters
- Milvus RAG Pipeline：https://milvus.io/docs/rag_pipeline.md
