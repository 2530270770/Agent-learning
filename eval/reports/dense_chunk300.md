# Dense Retrieval Baseline

- 生成时间（UTC）：2026-12-11T12:36:27.146481+00:00
- Git commit：95e4122a5a7765ad947e83d543194f176a660d80
- 数据集：`eval\datasets\rag_qa.jsonl`
- Dataset SHA256：`29c6cce4f92ae9485a7cfe2d9c5231fe4218827c0f58d38f13bc52a896fb86b9`
- Query 数量：52 （正样本 32 / 负样本 20）
- Embedding：`BAAI/bge-small-zh-v1.5`
- FAISS：`FAISS IndexFlatIP`

## 阈值实验

### min_score = 0.000

| K | Precision@K | Precision@Returned* | Recall@K | MRR |
|---:|---:|---:|---:|---:|
| 1 | 0.9375 | 0.9375 | 0.9219 | 0.9375 |
| 3 | 0.3438 | 0.3438 | 1.0000 | 0.9688 |
| 5 | 0.2063 | 0.2063 | 1.0000 | 0.9688 |

- Empty Rate：0.0000
- 正样本 Top-1 hit / Top-K only / Missed：30 / 2 / 0

#### 负样本拒答表现

| False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|
| 1.0000 | 0.0000 | 20 |
- near_domain: FPR=1.0000, Abstention=0.0000 (12/12 false positives)
- out_of_domain: FPR=1.0000, Abstention=0.0000 (8/8 false positives)


### min_score = 0.200

| K | Precision@K | Precision@Returned* | Recall@K | MRR |
|---:|---:|---:|---:|---:|
| 1 | 0.9375 | 0.9375 | 0.9219 | 0.9375 |
| 3 | 0.3438 | 0.3438 | 1.0000 | 0.9688 |
| 5 | 0.2063 | 0.2063 | 1.0000 | 0.9688 |

- Empty Rate：0.0000
- 正样本 Top-1 hit / Top-K only / Missed：30 / 2 / 0

#### 负样本拒答表现

| False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|
| 1.0000 | 0.0000 | 20 |
- near_domain: FPR=1.0000, Abstention=0.0000 (12/12 false positives)
- out_of_domain: FPR=1.0000, Abstention=0.0000 (8/8 false positives)


### min_score = 0.300

| K | Precision@K | Precision@Returned* | Recall@K | MRR |
|---:|---:|---:|---:|---:|
| 1 | 0.9375 | 0.9375 | 0.9219 | 0.9375 |
| 3 | 0.3438 | 0.3438 | 1.0000 | 0.9688 |
| 5 | 0.2063 | 0.2063 | 1.0000 | 0.9688 |

- Empty Rate：0.0000
- 正样本 Top-1 hit / Top-K only / Missed：30 / 2 / 0

#### 负样本拒答表现

| False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|
| 1.0000 | 0.0000 | 20 |
- near_domain: FPR=1.0000, Abstention=0.0000 (12/12 false positives)
- out_of_domain: FPR=1.0000, Abstention=0.0000 (8/8 false positives)


### min_score = 0.400

| K | Precision@K | Precision@Returned* | Recall@K | MRR |
|---:|---:|---:|---:|---:|
| 1 | 0.9375 | 0.9375 | 0.9219 | 0.9375 |
| 3 | 0.3438 | 0.3646 | 1.0000 | 0.9688 |
| 5 | 0.2063 | 0.2354 | 1.0000 | 0.9688 |

- Empty Rate：0.0000
- 正样本 Top-1 hit / Top-K only / Missed：30 / 2 / 0

#### 负样本拒答表现

| False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|
| 1.0000 | 0.0000 | 20 |
- near_domain: FPR=1.0000, Abstention=0.0000 (12/12 false positives)
- out_of_domain: FPR=1.0000, Abstention=0.0000 (8/8 false positives)


### min_score = 0.500

| K | Precision@K | Precision@Returned* | Recall@K | MRR |
|---:|---:|---:|---:|---:|
| 1 | 0.9062 | 0.9062 | 0.8906 | 0.9062 |
| 3 | 0.3333 | 0.3802 | 0.9688 | 0.9375 |
| 5 | 0.2000 | 0.2625 | 0.9688 | 0.9375 |

- Empty Rate：0.0312
- 正样本 Top-1 hit / Top-K only / Missed：29 / 2 / 1

#### 负样本拒答表现

| False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|
| 0.6500 | 0.3500 | 13 |
- near_domain: FPR=0.7500, Abstention=0.2500 (9/12 false positives)
- out_of_domain: FPR=0.5000, Abstention=0.5000 (4/8 false positives)


### min_score = 0.600

| K | Precision@K | Precision@Returned* | Recall@K | MRR |
|---:|---:|---:|---:|---:|
| 1 | 0.8125 | 0.8125 | 0.7969 | 0.8125 |
| 3 | 0.3021 | 0.4479 | 0.8750 | 0.8438 |
| 5 | 0.1813 | 0.4193 | 0.8750 | 0.8438 |

- Empty Rate：0.1250
- 正样本 Top-1 hit / Top-K only / Missed：26 / 2 / 4

#### 负样本拒答表现

| False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|
| 0.1500 | 0.8500 | 3 |
- near_domain: FPR=0.2500, Abstention=0.7500 (3/12 false positives)
- out_of_domain: FPR=0.0000, Abstention=1.0000 (0/8 false positives)


### min_score = 0.700

| K | Precision@K | Precision@Returned* | Recall@K | MRR |
|---:|---:|---:|---:|---:|
| 1 | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
| 3 | 0.1667 | 0.4844 | 0.5000 | 0.5000 |
| 5 | 0.1000 | 0.4844 | 0.5000 | 0.5000 |

- Empty Rate：0.4688
- 正样本 Top-1 hit / Top-K only / Missed：16 / 0 / 16

#### 负样本拒答表现

| False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|
| 0.0000 | 1.0000 | 0 |
- near_domain: FPR=0.0000, Abstention=1.0000 (0/12 false positives)
- out_of_domain: FPR=0.0000, Abstention=1.0000 (0/8 false positives)


## 原始相似度分数分布（阈值过滤前）

| 样本组 | 数量 | Min | P25 | Median | P75 | Max |
|---|---:|---:|---:|---:|---:|---:|
| 正样本 Top-1 | 32 | 0.4819 | 0.6587 | 0.7044 | 0.7398 | 0.8355 |
| 正样本相关章节候选 | 33 | 0.4819 | 0.6590 | 0.6899 | 0.7392 | 0.8355 |
| 负样本 Top-1 | 20 | 0.4479 | 0.4958 | 0.5251 | 0.5666 | 0.6477 |

## Query 可回答性分类表现

| 阈值 | Precision | Recall | Specificity | F1 | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0.000 | 0.6154 | 1.0000 | 0.0000 | 0.7619 | 0.6154 |
| 0.200 | 0.6154 | 1.0000 | 0.0000 | 0.7619 | 0.6154 |
| 0.300 | 0.6154 | 1.0000 | 0.0000 | 0.7619 | 0.6154 |
| 0.400 | 0.6154 | 1.0000 | 0.0000 | 0.7619 | 0.6154 |
| 0.500 | 0.7045 | 0.9688 | 0.3500 | 0.8158 | 0.7308 |
| 0.600 | 0.9032 | 0.8750 | 0.8500 | 0.8889 | 0.8654 |
| 0.700 | 1.0000 | 0.5312 | 1.0000 | 0.6939 | 0.7115 |

## 指标定义与实验边界

- 指标对 Query 做宏平均。
- Precision@K = Top-K 中命中的去重 source/page/section 单元数 / 固定 K；未返回满 K 条时仍以 K 为分母。
- Precision@Returned* = 命中的去重评估单元 / 实际返回的去重评估单元；用于观察返回结果纯度，不能替代固定 K 的 Precision@K。
- Recall@K 的分母是人工标注 relevant_items 数量；允许一条 Query 标注多个相关章节。
- MRR 使用首次命中的排名。
- Empty Rate 是正样本过滤阈值后无结果的比例。
- 负样本 FPR / Abstention 是 Query-level 指标，与 K 无关；检索器只要返回至少一个候选就记为 false positive。
- Query-level answerability precision/recall/specificity/F1/accuracy 将“是否返回候选”作为可回答预测，不等于最终 LLM 答案正确率。
- Raw Top-1 score 分布用于观察正负样本分数重叠；相似度分数不是概率或置信度。
- IndexFlatIP 返回原始内积分数；Query 与文档向量均 L2 归一化时，内积等于 cosine similarity。
- 本报告记录实验配置和数据指纹；指标必须来自实际运行，不预填虚构数值。
