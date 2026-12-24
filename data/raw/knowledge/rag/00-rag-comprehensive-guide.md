# RAG 深度工程手册：从数据摄取到可评估的知识问答系统

## 1. RAG 的目标与系统边界

Retrieval-Augmented Generation（RAG，检索增强生成）是一种将外部知识检索与大语言模型生成结合的系统架构。它并不是简单地把几段文本拼接到 Prompt 后面，而是建立一条可维护、可评估、可追踪的数据处理和推理流水线。用户提出问题后，系统先从知识源中找到证据，再把经过筛选和组织的证据交给模型生成答案。

RAG 主要解决三个问题。第一，模型参数中没有包含某些私有、实时或领域知识。第二，模型即使见过相关知识，也可能无法准确回忆具体细节。第三，企业系统需要回答能够追溯到来源的内容，而不是只依赖模型内部参数。RAG 可以缓解这些问题，但不能保证完全消除幻觉。错误的文档、错误的切块、错误的召回和不恰当的生成仍然会导致错误答案。

一个完整系统通常包含离线索引流水线和在线查询流水线。离线阶段负责采集、解析、清洗、切块、元数据抽取、Embedding、索引写入和版本管理。在线阶段负责查询理解、Query Rewrite、Dense/Sparse 检索、融合、过滤、重排、上下文压缩、Prompt 构造、生成、引用和日志记录。两条流水线通过文档 ID、Chunk ID、索引版本和模型版本建立联系。

## 2. 数据摄取：原始文件不等于可检索知识

知识源可能包括 Markdown、PDF、DOCX、HTML、数据库记录、API 文档、代码仓库和工单。不同格式需要不同解析策略。PDF 可能包含双栏排版、页眉页脚、表格和扫描图片；DOCX 可能包含标题样式、表格和脚注；Markdown 有明确标题层级、代码块和列表；代码文件则需要保留语法结构。

解析阶段至少需要保留 source、document_id、title、file_type、page、section_path、created_at、updated_at 等元数据。对企业知识库还可能需要 tenant_id、department、access_level、language 和 document_status。元数据不仅用于展示，也参与过滤、权限控制、版本更新和引用定位。

清洗不等于删除所有格式。页眉页脚、重复导航和乱码可以去除，但标题、列表层级、表格列关系、代码块和警告信息通常具有语义价值。若把表格简单拼接为一串文本，模型可能无法知道某个值属于哪一列。应尽量把表格转为带字段名的结构化文本，或在元数据中保存表格结构。

## 3. Chunking：为什么切块策略决定检索上限

Embedding 模型有最大输入长度，检索系统也需要控制上下文粒度。整篇文档作为一个向量，可能因为主题过多而产生语义稀释；过小的 Chunk 则可能丢失定义、前提和上下文。Chunking 的目标不是机械地达到某个字符数，而是让每个块尽可能表达一个相对完整、可独立检索的知识单元。

常见策略包括：
- Fixed-size：按 token 或字符窗口切分，简单稳定，但可能切断句子和段落。
- Recursive：优先按标题、段落、句子等分隔符递归切分，尽量保留自然边界。
- Semantic：根据句子之间的语义变化决定边界，需要额外模型或相似度计算。
- Structure-aware：依据 Markdown 标题、HTML DOM、PDF 页码、代码语法树等结构切分。
- Parent–Child：先生成较大的 Parent，再切成更小的 Leaf，兼顾召回粒度与上下文完整性。

Chunk Size 和 Overlap 是两个常见参数。Chunk Size 过小，语义上下文容易断裂；过大则可能让向量表达多个主题，降低定位精度。Overlap 可以缓解边界信息丢失，但会带来重复内容、索引膨胀和重复召回。Overlap 不应被视为越大越好，应根据文档结构、查询类型和模型窗口进行实验。

对 Markdown 文档，建议将标题路径附加到 Chunk，例如“Milvus > Vector Index > HNSW”。这样 Leaf 即使只包含某个参数的说明，也能携带上级主题信息。对代码文档，应尽量让函数定义、参数、返回值和关键调用关系保持在同一语义单元内。

## 4. Embedding 与 Dense Retrieval

Embedding 模型将文本转换成固定维度向量。模型训练目标通常使语义相关文本在向量空间中靠近。Query 和 Document 是否需要不同前缀、是否使用 instruction、最大 token 长度、归一化策略，都取决于具体模型。不能假设所有 Embedding 模型都可以互换。

向量维度必须与 Milvus Collection 的向量字段维度一致。若更换模型导致维度或向量空间变化，应建立新索引或执行完整迁移，不能把不同模型产生的向量混在同一个语义空间中。即使两个模型输出维度相同，也不代表向量可以混合比较。

Dense Retrieval 的流程是：对 Query 生成向量；在向量数据库中按指定 metric 搜索；应用 metadata filter；获取 top_k 候选；将结果映射为统一的 RetrievalCandidate。IP、COSINE、L2 的分数方向和尺度不同，统一接口应明确 score 与 rank 的语义，避免后续 RRF 或排序时误用。

## 5. Sparse Retrieval 与 BM25

BM25 根据词频、逆文档频率和文档长度进行相关性评分。词频 TF 反映查询词在当前文档中出现的次数；IDF 反映词项在整个语料中的区分能力；长度归一化用于避免长文档仅凭包含更多词获得优势。k1 控制词频饱和，b 控制长度归一化程度。

Sparse Retrieval 适合精确术语、错误码、函数名、产品型号、版本号和专有名词。中文分词质量尤其重要，英文技术文档也要处理连字符、下划线、大小写和代码 token。Analyzer 需要通过真实语料测试，而不是只看默认分词效果。

Dense 和 Sparse 的互补性来自两者表示机制不同。Dense 可以理解“容器编排平台中的工作负载实例”与“Pod”之间的语义关系；Sparse 更容易命中精确字符串 Pod、Deployment、HPA。对于技术知识库，两者结合通常比只依赖单一路径更稳健，但最终效果仍需评估。

## 6. Hybrid Retrieval 与 RRF

Hybrid Retrieval 并行或串行执行 Dense 与 Sparse 检索，再融合候选。最简单的分数加权方式是对两路 score 做归一化后加权，但不同检索器的 score 分布经常不一致，归一化方式会影响结果。RRF 通过排名融合降低了对原始分数尺度的依赖。

典型 RRF 形式为：对候选文档 d，在每个检索列表中找到其排名 r，累加 1/(k+r)。k 是平滑常数。若候选同时在 Dense 和 Sparse 中排名靠前，其融合分会更高。实现时必须定义唯一键、重复候选处理、缺失排名处理、并列排序和最终候选截断。

Dense 和 Sparse 并发执行时，可以使用 asyncio 或线程池，取决于底层 SDK 是否提供异步接口。并发能减少串行等待，但不能无限增加线程数。需要配置超时、异常降级、连接池和最大并发。若 Sparse 失败，系统可以返回 Dense 结果，但应在日志中记录 degraded mode，不能静默假装 Hybrid 正常运行。

## 7. Parent–Child 与上下文恢复

Parent–Child 的核心思想是将“召回粒度”和“生成上下文粒度”分离。Leaf 小而精确，适合向量检索；Parent 较大，适合回答时提供上下文。Leaf 通常保存 parent_id，Parent Store 通过 parent_id 加载完整文本。

层级索引构建需要稳定 ID、明确的父子映射和版本策略。每个 Parent 下的 Leaf 数量应有统计；若文档过短，一个 Parent 可能只有一个 Leaf，Auto-merging 就没有意义。若 Parent 过大，合并后又可能引入大量无关内容。父子粒度要通过评估决定。

Auto-merging 根据同一 Parent 下命中的 Leaf 数量或比例决定是否提升为 Parent。它的目的不是单纯增加上下文长度，而是在足够多兄弟块都相关时恢复更完整的上下文。需要记录 parent_id、child_total、matched_children、ratio、threshold 和最终动作。若始终不触发，应先检查层级数据与候选分布，再考虑阈值。

## 8. Reranking：从高召回候选到高精度上下文

Retriever 通常优先保证 Recall，先取回一批可能相关的候选；Reranker 再使用 Query 与候选文本的交互式模型计算相关性，重新排序。Cross-Encoder 能同时读取 Query 和 Document，通常比单独向量相似度更精细，但推理成本更高。

Reranker 不应该对整个知识库运行，而是对有限候选池执行。候选池过小可能漏掉正确答案，过大则增加延迟和成本。评估时应比较 Rerank 前后的 MRR、nDCG、Recall@K、P95 延迟以及上下文长度。Reranker 也可能把某些正确但表述不同的候选排低，因此不能只凭单个示例判断。

## 9. Context Assembly、压缩与引用

最终上下文不是简单地把 top_k 文本拼接起来。系统需要去重、排序、截断、按来源分组，并在 token budget 内选择证据。重复内容会浪费窗口；过度压缩可能删除关键限定条件；只保留高分片段可能失去解释一个复杂问题所需的步骤关系。

Evidence Pack 可以把每段证据表示为 source、document_id、chunk_id、page、section_path、text、retrieval_score 和 rank。生成模型应基于 Evidence Pack 回答，并将引用绑定到具体来源。引用不能由模型凭空生成，也不能把检索结果的标题当成证据本身。

当证据不足时，系统应允许回答“知识库中没有足够信息”，或明确指出哪些子问题缺乏证据。拒答阈值需要通过负样本评估，不能简单地把相似度低于某个任意数值视为无答案，因为不同模型和 metric 的分数不可直接比较。

## 10. Agentic RAG 与检索路由

传统 RAG 通常执行固定链路；Agentic RAG 则让 Agent 根据问题决定是否检索、检索几次、使用何种工具，以及是否需要拆分问题。它适合多步骤问题，但也可能引入额外延迟、工具循环和不确定性。

Query Routing 可以根据问题类型选择 Dense、Sparse、Hybrid、SQL、Web 或特定知识库。Query Decomposition 把复杂问题拆成子问题，分别检索后再综合。Multi-query 通过生成多个表达方式扩大召回覆盖。HyDE 先生成假设性答案或文档，再用其向量检索。每种方法都有成本和失败模式，不能无差别地应用于所有 Query。

Agent 的工具调用应具有明确输入 Schema、超时、错误返回和权限边界。工具输出是数据，不应被当作系统指令。对于高风险写操作，应该设置 Human-in-the-loop 审批。Agent 也需要最大迭代次数、Token Budget、工具调用预算和超时限制。

## 11. 检索评估与端到端评估

检索评估需要标注 Query 与相关文档或 Chunk 的对应关系。Recall@K 衡量相关证据是否进入前 K 个结果；MRR 关注第一个相关结果的排名；nDCG 考虑多个结果的相关等级和排序位置。Precision@K 关注前 K 个结果中相关项的比例。

负样本非常重要。没有答案的问题可以检验系统是否过度召回、是否错误地生成看似合理的答案。评估集应覆盖不同难度、不同表达、精确术语、跨段问题、版本差异、无答案问题和多跳问题。

端到端评估还要关注答案正确性、事实忠实度、引用准确率、完整性、拒答质量、延迟和成本。检索指标提升不必然意味着最终答案质量提升。反之，答案偶然正确也不代表检索可靠。建议分别评估 Retrieval、Reranking、Context Assembly 和 Generation。

## 12. 数据更新、删除与索引版本

知识库文件发生新增、修改或删除时，不能只把新文本追加到向量数据库。应建立文档级同步流程：计算内容 hash；识别新增、修改和删除；解析并生成新 Chunk；为新版本生成向量；更新 Parent Store；清理旧版本关联记录；记录索引版本和构建状态。

若更新过程中先删除旧数据再写入新数据，可能出现短暂空窗。更安全的方式是构建新版本索引，验证成功后切换 alias 或应用层版本指针，再逐步清理旧版本。具体实现要考虑 Milvus Collection、PostgreSQL Parent Store 和应用缓存之间的一致性。

## 13. 性能与成本预算

RAG 延迟可以拆为 Query Rewrite、Embedding、Dense Search、Sparse Search、Fusion、Parent Lookup、Rerank、Context Assembly 和 LLM Generation。应分别记录 P50、P95、P99，而不是只记录平均耗时。并发执行的检索阶段要记录各自耗时与总墙钟时间。

缓存可以用于 Query Embedding、检索结果或文档解析结果，但缓存键必须包含影响结果的版本信息，例如 embedding_model_version、index_version、filter 和检索参数。否则模型或索引更新后可能返回旧结果。缓存还要考虑 TTL、容量、击穿、失效和多租户隔离。

## 14. 常见故障模式

- 召回不到：检查文档是否被摄取、切块是否丢失、Embedding 模型是否匹配、过滤是否过严。
- 召回很多但不相关：检查 Chunk 粒度、查询改写、Sparse Analyzer、候选池和过滤条件。
- Hybrid 比 Dense 更差：检查 RRF 去重键、两路候选数量、Sparse 噪声和数据一致性。
- Auto-merging 不触发：检查 Parent 是否有多个 Leaf、候选是否覆盖兄弟 Leaf、阈值和父子映射。
- 回答引用错误：检查 Evidence Pack 与最终 Prompt 的引用 ID 是否稳定，禁止模型自行编造来源。
- 延迟突然上升：拆分各阶段耗时，检查 Milvus Load、索引状态、线程池、LLM 限流和外部服务超时。
- 更新后仍检索旧内容：检查索引版本、缓存键、旧 Chunk 删除和 Parent Store 清理。

## 15. 建议的工程验收顺序

先完成可复现的 Dense Baseline；然后加入 Sparse 和 Hybrid；接着引入 Parent–Child；验证 Auto-merging 的真实触发条件；再加入 Reranker；之后构建 Evidence Pack 和 Citation；最后扩展 Agentic RAG、路由和多工具编排。每个阶段都应保留基线、评估数据集和报告。

一个合格的 RAG 工程项目不只是“能回答问题”，还应能解释每个候选从哪里来、为什么被选中、使用了什么索引、经过哪些排序步骤、使用了哪些证据、在什么版本下构建，以及当依赖服务不可用时系统如何降级。
