# Flat Hybrid vs Hierarchical Hybrid 对照实验

- 实验时间（UTC）：2026-12-27T13:31:32.800323+00:00
- Git commit：7aa051d613b49429d36ecbd05e8e9c7c055c2d90
- Dataset：`eval/datasets/rag_qa.jsonl`
- Dataset SHA256：`da53d9b2c80c8c6b5294c3283f31bc73614c7867da6667e0fed50d8579547c59`
- Query：52（正样本 36 / 负样本 16）
- Corpus SHA256：`c8d286b7ff3e0ebf79c2f4c3604c5fd8133813447e05a440578bed4a57cba8a9`
- Top-K：[1, 3, 5]；重复轮数：3

## 核心指标

| 检索方案 | K | Precision@K | Precision@Returned | Recall@K | MRR |
|---|---:|---:|---:|---:|---:|
| flat_hybrid | 1 | 0.5278 | 0.5278 | 0.5278 | 0.5278 |
| flat_hybrid | 3 | 0.2685 | 0.3519 | 0.8056 | 0.6528 |
| flat_hybrid | 5 | 0.1778 | 0.2282 | 0.8889 | 0.6722 |
| hierarchical_hybrid | 1 | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| hierarchical_hybrid | 3 | 0.1574 | 0.1574 | 0.4722 | 0.3519 |
| hierarchical_hybrid | 5 | 0.1444 | 0.1444 | 0.7222 | 0.4102 |

## 父节点包含答案的结构覆盖指标

该指标与章节精确命中分开统计：L3 要求章节精确匹配；L2 章节路径是标注章节的祖先时算覆盖；L1 同源文档根节点视为覆盖该文档中的标注章节。L1/L2 是结构包含代理指标，不代表对答案文本做了语义验证。

| 检索方案 | K | Precision@K | Precision@Returned | Parent Context Recall@K | MRR |
|---|---:|---:|---:|---:|---:|
| flat_hybrid | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| flat_hybrid | 3 | 0.8241 | 0.9907 | 1.0000 | 1.0000 |
| flat_hybrid | 5 | 0.7778 | 0.9681 | 1.0000 | 1.0000 |
| hierarchical_hybrid | 1 | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| hierarchical_hybrid | 3 | 0.1574 | 0.1574 | 0.4722 | 0.3519 |
| hierarchical_hybrid | 5 | 0.1444 | 0.1444 | 0.7222 | 0.4102 |

## 延迟与上下文成本

| 检索方案 | P50 (ms) | P95 (ms) | 平均上下文 Token | P95 Token |
|---|---:|---:|---:|---:|
| flat_hybrid | 14.89 | 27.83 | 1431.6 | 1657.8 |
| hierarchical_hybrid | 32.17 | 43.38 | 2679.8 | 3635.3 |

## Auto-merging 统计

| 指标 | Hierarchical Hybrid |
|---|---:|
| 发生合并的 Query 数 | 47 |
| Query Merge Rate | 90.38% |
| 合并 Parent 总数 | 161 |
| 平均每 Query 合并 Parent 数 | 3.10 |
| 被 Parent 替代的 Leaf 数 | 324 |
| Leaf 压缩率 | 31.15% |

## 负样本拒答表现

| 检索方案 | False Positive Rate | Abstention Rate |
|---|---:|---:|
| flat_hybrid | 1.0000 | 0.0000 |
| hierarchical_hybrid | 1.0000 | 0.0000 |

## 实验设计与口径

- 两组读取同一份 JSONL 数据集；报告记录数据集 SHA256，确保 Query 与人工标注一致。
- 两组使用相同的 Milvus Dense / Sparse 后端、Embedding、RRF k、Hybrid candidate multiplier、Top-K 和 min_score=None。
- Flat Hybrid 直接返回 L3 Leaf；Hierarchical Hybrid 在同样的 Dense + BM25 + RRF 之后读取 PostgreSQL ParentStore，并按 leaf_count 覆盖率执行 L3→L2 Auto-merging。
- 质量指标只使用每个方案最后一轮结果；重复轮次用于延迟测量，不把重复 Query 当成额外标注样本。
- 延迟包含检索器调用（Embedding、Dense/Sparse 查询、RRF；分层方案还包含 ParentStore 读取和 Auto-merging），不包含 LLM 生成和上下文 Token 计数。
- 上下文 Token 使用项目现有 count_tokens 与 format_retrieved_context；同一 max_tokens 预算，按检索顺序加入候选。
- Precision / Recall / MRR 沿用 eval.retrieval.metrics，按 source/page/section 评估单元匹配。
- Query Merge Rate = 至少合并一个 Parent 的 Query 数 / 全部 Query 数。
- Leaf Compression Rate = 被 Parent 替代的 Leaf 数 / 分层检索实际召回的 Leaf 候选总数。该指标描述候选压缩，不等价于 Token 节省。
- 负样本 FPR 仅表示检索器是否返回任何候选，不代表 LLM 最终回答错误率。
- 两组共用相同的知识源文件，但使用各自预先构建的 Flat / Hierarchical Collection；实验不会自动重建索引。

## 配置与环境

```json
{
  "embedding_model": "BAAI/bge-small-zh-v1.5",
  "embedding_dimension": 512,
  "dense_backend": "milvus",
  "flat_dense_collection": "knowledge_chunks_rerank_medical_flat_450",
  "flat_sparse_collection": "knowledge_chunks_rerank_medical_flat_450_sparse",
  "hierarchical_dense_collection": "knowledge_chunks_rerank_medical_450",
  "hierarchical_sparse_collection": "knowledge_chunks_rerank_medical_450_sparse",
  "parent_store": "PostgreSQL",
  "metric": "IP",
  "rrf_k": 60,
  "hybrid_candidate_multiplier": 2,
  "hierarchical_leaf_candidate_multiplier": 4,
  "flat_rrf_output_pool_multiplier": 4,
  "matched_pre_final_candidate_budget": 20,
  "l3_to_l2_merge_threshold": 0.5,
  "l2_to_l1_merge_threshold": 0.8,
  "min_children_to_merge": 2,
  "top_k": [
    1,
    3,
    5
  ],
  "min_score": null,
  "context_budget": 10000,
  "repeats": 3,
  "warmup_per_retriever": 1
}
```

## Per-query 结果

### flat_hybrid

- `med-gum-001` answerable=True latency=15.36ms context=1383 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\01-口腔健康-刷牙牙龈出血与牙龈炎.md :: 刷牙时牙龈出血：常见原因、处理方法与就医信号 > 核心结论
- `med-gum-002` answerable=True latency=12.77ms context=1355 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\01-口腔健康-刷牙牙龈出血与牙龈炎.md :: 刷牙时牙龈出血：常见原因、处理方法与就医信号 > 常见原因 > 2. 清洁方式不当
- `med-gum-003` answerable=True latency=13.99ms context=1420 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\01-口腔健康-刷牙牙龈出血与牙龈炎.md :: 刷牙时牙龈出血：常见原因、处理方法与就医信号 > 补充知识：牙龈炎的形成、护理与评估 > 持续出血的进一步判断
- `med-tooth-001` answerable=True latency=12.57ms context=1558 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\02-口腔健康-牙痛与牙齿敏感.md :: 牙痛与牙齿敏感：原因辨别、临时护理和牙科急症 > 常见原因及线索 > 牙本质敏感
- `med-tooth-002` answerable=True latency=15.75ms context=1511 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\02-口腔健康-牙痛与牙齿敏感.md :: 牙痛与牙齿敏感：原因辨别、临时护理和牙科急症 > 核心结论
- `med-tooth-003` answerable=True latency=13.42ms context=1271 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\02-口腔健康-牙痛与牙齿敏感.md :: 牙痛与牙齿敏感：原因辨别、临时护理和牙科急症 > 何时紧急就医
- `med-head-001` answerable=True latency=12.61ms context=1547 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 常见原因 > 紧张型头痛
- `med-head-002` answerable=True latency=16.69ms context=1665 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 需要补充的信息
- `med-head-003` answerable=True latency=15.87ms context=1572 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 何时预约就医
- `med-fever-001` answerable=True latency=13.77ms context=1321 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 补充知识：体温解释、病程观察与退热边界 > 观察记录与感染防护
- `med-fever-002` answerable=True latency=12.96ms context=1296 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 常见误区
- `med-fever-003` answerable=True latency=18.72ms context=1447 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 何时尽快就医或急诊
- `med-cough-001` answerable=True latency=13.66ms context=1336 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 常见原因 > 上呼吸道感染及感染后咳嗽
- `med-cough-002` answerable=True latency=12.39ms context=1157 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 常见原因 > 哮喘
- `med-cough-003` answerable=True latency=14.76ms context=1624 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 需要了解的信息
- `med-throat-001` answerable=True latency=12.94ms context=1267 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\06-呼吸系统-咽喉痛.md :: 咽喉痛：病毒感染、链球菌咽炎与需要就医的情况 > 常见原因 > 病毒性咽炎
- `med-throat-002` answerable=True latency=15.17ms context=1519 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\06-呼吸系统-咽喉痛.md :: 咽喉痛：病毒感染、链球菌咽炎与需要就医的情况 > 常见原因 > 链球菌性咽炎
- `med-throat-003` answerable=True latency=24.03ms context=1332 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\06-呼吸系统-咽喉痛.md :: 咽喉痛：病毒感染、链球菌咽炎与需要就医的情况 > 可以做什么
- `med-stomach-001` answerable=True latency=15.18ms context=1305 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\07-消化系统-胃痛反酸与消化不良.md :: 胃痛、反酸与消化不良：常见原因和就医判断 > 常见原因 > 功能性消化不良
- `med-stomach-002` answerable=True latency=16.19ms context=1421 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\07-消化系统-胃痛反酸与消化不良.md :: 胃痛、反酸与消化不良：常见原因和就医判断 > 常见原因 > 胃食管反流
- `med-stomach-003` answerable=True latency=15.12ms context=1523 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\07-消化系统-胃痛反酸与消化不良.md :: 胃痛、反酸与消化不良：常见原因和就医判断 > 补充知识：症状模式、检查与生活方式 > 场景化问答
- `med-diarrhea-001` answerable=True latency=12.66ms context=1433 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\08-消化系统-腹泻呕吐与脱水.md :: 腹泻、呕吐与脱水：补液原则和危险信号 > 补充知识：腹泻描述、补液机制与用药边界 > 口服补液盐为什么重要
- `med-diarrhea-002` answerable=True latency=12.83ms context=1750 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\08-消化系统-腹泻呕吐与脱水.md :: 腹泻、呕吐与脱水：补液原则和危险信号 > 补充知识：腹泻描述、补液机制与用药边界 > 场景化问答
- `med-diarrhea-003` answerable=True latency=15.94ms context=1543 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\08-消化系统-腹泻呕吐与脱水.md :: 腹泻、呕吐与脱水：补液原则和危险信号 > 何时就医
- `med-bp-001` answerable=True latency=16.26ms context=1652 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 正确测量家庭血压
- `med-bp-002` answerable=True latency=13.25ms context=1649 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 为什么高血压容易被忽视
- `med-bp-003` answerable=True latency=13.99ms context=1557 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 补充知识：血压测量、长期风险与随访 > 生活方式管理的具体方向
- `med-diabetes-001` answerable=True latency=15.20ms context=1350 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 补充知识：糖尿病类型、检查解释与并发症管理 > 场景化问答
- `med-diabetes-002` answerable=True latency=14.74ms context=1450 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 补充知识：糖尿病类型、检查解释与并发症管理 > 常用检查各自反映什么
- `med-diabetes-003` answerable=True latency=16.90ms context=1429 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 日常管理
- `med-emergency-001` answerable=True latency=15.84ms context=1390 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 胸痛危险信号
- `med-emergency-002` answerable=True latency=14.05ms context=1589 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 脑卒中警讯：FAST
- `med-emergency-003` answerable=True latency=13.69ms context=1311 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 现场应该做什么
- `med-meds-001` answerable=True latency=17.16ms context=1465 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 常见风险 > 重复成分
- `med-meds-002` answerable=True latency=13.87ms context=1485 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 常见风险 > 非甾体抗炎药（NSAIDs）
- `med-meds-003` answerable=True latency=15.43ms context=1522 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 补充知识：药品核对、相互作用与特殊人群 > 特殊人群需要额外核对
- `med-neg-near-001` answerable=False latency=12.69ms context=1341 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 补充知识：体温解释、病程观察与退热边界 > 退热处理的目标
- `med-neg-near-002` answerable=False latency=12.08ms context=1318 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 常见风险 > 非甾体抗炎药（NSAIDs）
- `med-neg-near-003` answerable=False latency=16.42ms context=1526 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 常见表现
- `med-neg-near-004` answerable=False latency=13.09ms context=1392 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 补充知识：药品核对、相互作用与特殊人群 > 抗生素使用与耐药
- `med-neg-near-005` answerable=False latency=13.72ms context=1473 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 何时预约就医
- `med-neg-near-006` answerable=False latency=15.10ms context=1423 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 补充知识：糖尿病类型、检查解释与并发症管理 > 并发症筛查为什么重要
- `med-neg-near-007` answerable=False latency=13.43ms context=1455 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 常见原因 > 哮喘
- `med-neg-near-008` answerable=False latency=14.65ms context=1647 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 补充知识：血压测量、长期风险与随访 > 生活方式管理的具体方向
- `med-neg-out-001` answerable=False latency=13.43ms context=1146 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 常见风险 > 药物相互作用
- `med-neg-out-002` answerable=False latency=14.71ms context=1059 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 补充知识：体温解释、病程观察与退热边界 > 观察记录与感染防护
- `med-neg-out-003` answerable=False latency=13.76ms context=1238 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 补充知识：急症识别、现场行动与问答优先级 > 卒中识别要关注突然出现的功能变化
- `med-neg-out-004` answerable=False latency=12.83ms context=1479 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\README.md :: 中文日常健康与医学知识库
- `med-neg-out-005` answerable=False latency=14.92ms context=1248 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 脑卒中警讯：FAST
- `med-neg-out-006` answerable=False latency=12.42ms context=1394 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 用户常见问法
- `med-neg-out-007` answerable=False latency=13.52ms context=1688 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 脑卒中警讯：FAST
- `med-neg-out-008` answerable=False latency=12.55ms context=1209 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\README.md :: 中文日常健康与医学知识库 > 内容来源与更新

### hierarchical_hybrid

- `med-gum-001` answerable=True latency=20.14ms context=3016 tokens returned=5 merged_parent=4 top1=data\raw\knowledge\01-口腔健康-刷牙牙龈出血与牙龈炎.md :: 刷牙时牙龈出血：常见原因、处理方法与就医信号 > 可以观察哪些线索
- `med-gum-002` answerable=True latency=24.33ms context=3275 tokens returned=5 merged_parent=5 top1=data\raw\knowledge\01-口腔健康-刷牙牙龈出血与牙龈炎.md :: 刷牙时牙龈出血：常见原因、处理方法与就医信号 > 补充知识：牙龈炎的形成、护理与评估 > 场景化问答
- `med-gum-003` answerable=True latency=23.07ms context=3055 tokens returned=5 merged_parent=4 top1=data\raw\knowledge\01-口腔健康-刷牙牙龈出血与牙龈炎.md :: 刷牙时牙龈出血：常见原因、处理方法与就医信号 > 核心结论
- `med-tooth-001` answerable=True latency=24.09ms context=3111 tokens returned=5 merged_parent=5 top1=data\raw\knowledge\02-口腔健康-牙痛与牙齿敏感.md :: 牙痛与牙齿敏感：原因辨别、临时护理和牙科急症 > 补充知识：疼痛特点、牙科评估与处理边界 > 疼痛特点能提供哪些线索
- `med-tooth-002` answerable=True latency=24.34ms context=2952 tokens returned=5 merged_parent=4 top1=data\raw\knowledge\02-口腔健康-牙痛与牙齿敏感.md :: 牙痛与牙齿敏感：原因辨别、临时护理和牙科急症 > 补充知识：疼痛特点、牙科评估与处理边界 > 疼痛特点能提供哪些线索
- `med-tooth-003` answerable=True latency=24.59ms context=3006 tokens returned=5 merged_parent=4 top1=data\raw\knowledge\02-口腔健康-牙痛与牙齿敏感.md :: 牙痛与牙齿敏感：原因辨别、临时护理和牙科急症 > 给问答 Agent 的回答要点
- `med-head-001` answerable=True latency=28.07ms context=3027 tokens returned=5 merged_parent=4 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 危险信号：立即急诊
- `med-head-002` answerable=True latency=35.19ms context=2914 tokens returned=5 merged_parent=6 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 需要补充的信息
- `med-head-003` answerable=True latency=22.67ms context=3423 tokens returned=5 merged_parent=5 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 补充知识：头痛评估、记录与危险分层 > 场景化问答
- `med-fever-001` answerable=True latency=26.13ms context=3022 tokens returned=5 merged_parent=4 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 补充知识：体温解释、病程观察与退热边界 > 场景化问答
- `med-fever-002` answerable=True latency=29.59ms context=3126 tokens returned=5 merged_parent=5 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 常见误区
- `med-fever-003` answerable=True latency=26.01ms context=2850 tokens returned=5 merged_parent=3 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 何时尽快就医或急诊
- `med-cough-001` answerable=True latency=24.11ms context=2156 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 补充知识：咳嗽病程、常见诱因与检查思路 > 场景化问答
- `med-cough-002` answerable=True latency=34.20ms context=2386 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 危险信号
- `med-cough-003` answerable=True latency=23.44ms context=2811 tokens returned=5 merged_parent=3 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 危险信号
- `med-throat-001` answerable=True latency=26.93ms context=2891 tokens returned=5 merged_parent=3 top1=data\raw\knowledge\06-呼吸系统-咽喉痛.md :: 咽喉痛：病毒感染、链球菌咽炎与需要就医的情况 > 补充知识：感染线索、支持性护理与局部并发症 > 需要警惕的局部并发症
- `med-throat-002` answerable=True latency=34.09ms context=2214 tokens returned=5 merged_parent=2 top1=data\raw\knowledge\06-呼吸系统-咽喉痛.md :: 咽喉痛：病毒感染、链球菌咽炎与需要就医的情况 > 常见原因 > 链球菌性咽炎
- `med-throat-003` answerable=True latency=26.93ms context=2472 tokens returned=5 merged_parent=3 top1=data\raw\knowledge\06-呼吸系统-咽喉痛.md :: 咽喉痛：病毒感染、链球菌咽炎与需要就医的情况 > 可以做什么
- `med-stomach-001` answerable=True latency=24.78ms context=2655 tokens returned=5 merged_parent=2 top1=data\raw\knowledge\07-消化系统-胃痛反酸与消化不良.md :: 胃痛、反酸与消化不良：常见原因和就医判断 > 核心结论
- `med-stomach-002` answerable=True latency=27.09ms context=2785 tokens returned=5 merged_parent=3 top1=data\raw\knowledge\07-消化系统-胃痛反酸与消化不良.md :: 胃痛、反酸与消化不良：常见原因和就医判断 > 生活方式建议
- `med-stomach-003` answerable=True latency=24.93ms context=3129 tokens returned=5 merged_parent=5 top1=data\raw\knowledge\07-消化系统-胃痛反酸与消化不良.md :: 胃痛、反酸与消化不良：常见原因和就医判断 > 给问答 Agent 的回答要点
- `med-diarrhea-001` answerable=True latency=22.23ms context=3643 tokens returned=5 merged_parent=5 top1=data\raw\knowledge\08-消化系统-腹泻呕吐与脱水.md :: 腹泻、呕吐与脱水：补液原则和危险信号 > 居家处理
- `med-diarrhea-002` answerable=True latency=28.69ms context=3466 tokens returned=5 merged_parent=4 top1=data\raw\knowledge\08-消化系统-腹泻呕吐与脱水.md :: 腹泻、呕吐与脱水：补液原则和危险信号 > 居家处理
- `med-diarrhea-003` answerable=True latency=24.61ms context=3545 tokens returned=5 merged_parent=5 top1=data\raw\knowledge\08-消化系统-腹泻呕吐与脱水.md :: 腹泻、呕吐与脱水：补液原则和危险信号 > 补充知识：腹泻描述、补液机制与用药边界 > 场景化问答
- `med-bp-001` answerable=True latency=33.42ms context=3846 tokens returned=5 merged_parent=5 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 正确测量家庭血压
- `med-bp-002` answerable=True latency=24.00ms context=3500 tokens returned=5 merged_parent=6 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 补充知识：血压测量、长期风险与随访 > 高血压为何需要长期管理
- `med-bp-003` answerable=True latency=29.04ms context=3637 tokens returned=5 merged_parent=5 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 补充知识：血压测量、长期风险与随访 > 高血压为何需要长期管理
- `med-diabetes-001` answerable=True latency=23.87ms context=2746 tokens returned=5 merged_parent=4 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 补充知识：糖尿病类型、检查解释与并发症管理 > 并发症筛查为什么重要
- `med-diabetes-002` answerable=True latency=22.74ms context=2996 tokens returned=5 merged_parent=7 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 补充知识：糖尿病类型、检查解释与并发症管理 > 常用检查各自反映什么
- `med-diabetes-003` answerable=True latency=21.95ms context=3275 tokens returned=5 merged_parent=7 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 补充知识：糖尿病类型、检查解释与并发症管理 > 低血糖与高血糖风险管理
- `med-emergency-001` answerable=True latency=37.77ms context=3175 tokens returned=5 merged_parent=4 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 胸痛危险信号
- `med-emergency-002` answerable=True latency=36.49ms context=2946 tokens returned=5 merged_parent=3 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 脑卒中警讯：FAST
- `med-emergency-003` answerable=True latency=30.25ms context=3186 tokens returned=5 merged_parent=3 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 补充知识：急症识别、现场行动与问答优先级 > 等待急救时的安全措施
- `med-meds-001` answerable=True latency=26.36ms context=2228 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 补充知识：药品核对、相互作用与特殊人群 > 核对药品时先看通用名和有效成分
- `med-meds-002` answerable=True latency=34.49ms context=2707 tokens returned=5 merged_parent=2 top1=data\raw\knowledge\07-消化系统-胃痛反酸与消化不良.md :: 胃痛、反酸与消化不良：常见原因和就医判断 > 生活方式建议
- `med-meds-003` answerable=True latency=32.25ms context=1785 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 特殊人群
- `med-neg-near-001` answerable=False latency=25.19ms context=2077 tokens returned=5 merged_parent=2 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 常见误区
- `med-neg-near-002` answerable=False latency=22.17ms context=2151 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\03-常见症状-头痛.md :: 头痛：常见类型、危险信号与就医准备 > 给问答 Agent 的回答要点
- `med-neg-near-003` answerable=False latency=29.83ms context=2209 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 常见表现
- `med-neg-near-004` answerable=False latency=34.06ms context=2795 tokens returned=5 merged_parent=3 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 补充知识：药品核对、相互作用与特殊人群 > 抗生素使用与耐药
- `med-neg-near-005` answerable=False latency=34.80ms context=1638 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 补充知识：急症识别、现场行动与问答优先级 > 其他胸痛急症的警示表现
- `med-neg-near-006` answerable=False latency=37.43ms context=2279 tokens returned=5 merged_parent=2 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 补充知识：糖尿病类型、检查解释与并发症管理 > 常用检查各自反映什么
- `med-neg-near-007` answerable=False latency=38.98ms context=1845 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\05-呼吸系统-咳嗽.md :: 咳嗽：常见原因、持续时间与危险信号 > 补充知识：咳嗽病程、常见诱因与检查思路 > 根据病程组织判断
- `med-neg-near-008` answerable=False latency=34.97ms context=3634 tokens returned=5 merged_parent=6 top1=data\raw\knowledge\09-慢性病-高血压.md :: 高血压：家庭测量、风险理解与长期管理 > 补充知识：血压测量、长期风险与随访 > 高血压为何需要长期管理
- `med-neg-out-001` answerable=False latency=42.12ms context=1787 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\12-用药安全-常见药物与自我用药.md :: 用药安全：非处方药、重复成分与特殊人群 > 补充知识：药品核对、相互作用与特殊人群 > 建立个人用药清单
- `med-neg-out-002` answerable=False latency=34.67ms context=1903 tokens returned=5 merged_parent=2 top1=data\raw\knowledge\04-常见症状-成人发热.md :: 成人发热：体温观察、常见原因与就医时机 > 补充知识：体温解释、病程观察与退热边界 > 观察记录与感染防护
- `med-neg-out-003` answerable=False latency=30.23ms context=842 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 现场应该做什么
- `med-neg-out-004` answerable=False latency=37.09ms context=1571 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\10-慢性病-糖尿病.md :: 糖尿病：早期表现、筛查与日常管理 > 补充知识：糖尿病类型、检查解释与并发症管理 > 常用检查各自反映什么
- `med-neg-out-005` answerable=False latency=32.87ms context=2159 tokens returned=5 merged_parent=2 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 脑卒中警讯：FAST
- `med-neg-out-006` answerable=False latency=30.95ms context=2101 tokens returned=5 merged_parent=1 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 脑卒中警讯：FAST
- `med-neg-out-007` answerable=False latency=32.80ms context=1948 tokens returned=5 merged_parent=2 top1=data\raw\knowledge\11-急症识别-胸痛与卒中.md :: 急症识别：胸痛、心肌梗死与脑卒中警讯 > 补充知识：急症识别、现场行动与问答优先级 > 卒中识别要关注突然出现的功能变化
- `med-neg-out-008` answerable=False latency=41.99ms context=1453 tokens returned=5 merged_parent=0 top1=data\raw\knowledge\README.md :: 中文日常健康与医学知识库 > 内容来源与更新
