# Dense Retrieval Baseline

- 生成时间（UTC）：2026-12-11T12:06:31.433739+00:00
- Git commit：ec5e77c50526b2c586e68fa2fe1a5bcde796ebaf
- 数据集：`eval\datasets\rag_qa.jsonl`
- Dataset SHA256：`7ce4a23c05eafb48291a2a1bbb02a53fae6f5a42fc6e17a300346acf4594fbf0`
- Query 数量：52 （正样本 32 / 负样本 20）
- Embedding：`BAAI/bge-small-zh-v1.5`
- FAISS：`FAISS IndexFlatIP`

## 阈值实验

### min_score = 0.000

| K | Precision@K* | Recall@K | MRR |
|---:|---:|---:|---:|
| 1 | 0.9062 | 0.9062 | 0.9062 |
| 3 | 0.3333 | 1.0000 | 0.9531 |
| 5 | 0.2000 | 1.0000 | 0.9531 |

- Empty Rate：0.0000
- 正样本 Top-1 hit / Top-K only / Missed：29 / 3 / 0

#### 负样本拒答表现

| K | False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|---:|
| 1 | 1.0000 | 0.0000 | 20 |
| 3 | 1.0000 | 0.0000 | 20 |
| 5 | 1.0000 | 0.0000 | 20 |


### min_score = 0.200

| K | Precision@K* | Recall@K | MRR |
|---:|---:|---:|---:|
| 1 | 0.9062 | 0.9062 | 0.9062 |
| 3 | 0.3333 | 1.0000 | 0.9531 |
| 5 | 0.2000 | 1.0000 | 0.9531 |

- Empty Rate：0.0000
- 正样本 Top-1 hit / Top-K only / Missed：29 / 3 / 0

#### 负样本拒答表现

| K | False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|---:|
| 1 | 1.0000 | 0.0000 | 20 |
| 3 | 1.0000 | 0.0000 | 20 |
| 5 | 1.0000 | 0.0000 | 20 |


### min_score = 0.300

| K | Precision@K* | Recall@K | MRR |
|---:|---:|---:|---:|
| 1 | 0.9062 | 0.9062 | 0.9062 |
| 3 | 0.3333 | 1.0000 | 0.9531 |
| 5 | 0.2000 | 1.0000 | 0.9531 |

- Empty Rate：0.0000
- 正样本 Top-1 hit / Top-K only / Missed：29 / 3 / 0

#### 负样本拒答表现

| K | False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|---:|
| 1 | 1.0000 | 0.0000 | 20 |
| 3 | 1.0000 | 0.0000 | 20 |
| 5 | 1.0000 | 0.0000 | 20 |


### min_score = 0.400

| K | Precision@K* | Recall@K | MRR |
|---:|---:|---:|---:|
| 1 | 0.9062 | 0.9062 | 0.9062 |
| 3 | 0.3542 | 1.0000 | 0.9531 |
| 5 | 0.2292 | 1.0000 | 0.9531 |

- Empty Rate：0.0000
- 正样本 Top-1 hit / Top-K only / Missed：29 / 3 / 0

#### 负样本拒答表现

| K | False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|---:|
| 1 | 1.0000 | 0.0000 | 20 |
| 3 | 1.0000 | 0.0000 | 20 |
| 5 | 1.0000 | 0.0000 | 20 |


### min_score = 0.500

| K | Precision@K* | Recall@K | MRR |
|---:|---:|---:|---:|
| 1 | 0.8750 | 0.8750 | 0.8750 |
| 3 | 0.3698 | 0.9688 | 0.9219 |
| 5 | 0.2563 | 0.9688 | 0.9219 |

- Empty Rate：0.0312
- 正样本 Top-1 hit / Top-K only / Missed：28 / 3 / 1

#### 负样本拒答表现

| K | False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|---:|
| 1 | 0.6500 | 0.3500 | 13 |
| 3 | 0.6500 | 0.3500 | 13 |
| 5 | 0.6500 | 0.3500 | 13 |


### min_score = 0.600

| K | Precision@K* | Recall@K | MRR |
|---:|---:|---:|---:|
| 1 | 0.7812 | 0.7812 | 0.7812 |
| 3 | 0.4323 | 0.8750 | 0.8281 |
| 5 | 0.4036 | 0.8750 | 0.8281 |

- Empty Rate：0.1250
- 正样本 Top-1 hit / Top-K only / Missed：25 / 3 / 4

#### 负样本拒答表现

| K | False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|---:|
| 1 | 0.1500 | 0.8500 | 3 |
| 3 | 0.1500 | 0.8500 | 3 |
| 5 | 0.1500 | 0.8500 | 3 |


### min_score = 0.700

| K | Precision@K* | Recall@K | MRR |
|---:|---:|---:|---:|
| 1 | 0.5000 | 0.5000 | 0.5000 |
| 3 | 0.4844 | 0.5000 | 0.5000 |
| 5 | 0.4844 | 0.5000 | 0.5000 |

- Empty Rate：0.4688
- 正样本 Top-1 hit / Top-K only / Missed：16 / 0 / 16

#### 负样本拒答表现

| K | False Positive Rate | Abstention Rate | FP 数量 |
|---:|---:|---:|---:|
| 1 | 0.0000 | 1.0000 | 0 |
| 3 | 0.0000 | 1.0000 | 0 |
| 5 | 0.0000 | 1.0000 | 0 |


## 指标定义与实验边界

- 指标对 Query 做宏平均。
- *Precision@K 按 source/page/section 去重后的检索单元计算，不是逐 chunk precision。
- Recall@K 的分母是人工标注 relevant_items 数量。
- MRR 使用首次命中的排名。
- Empty Rate 是过滤阈值后无结果的 Query 比例。
- IndexFlatIP 返回原始内积分数；Query 与文档向量均 L2 归一化时，内积等于 cosine similarity。
- 本报告记录实验配置和数据指纹；指标必须来自实际运行，不预填虚构数值。
