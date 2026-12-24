# Milvus 向量索引：FLAT、IVF_FLAT 与 HNSW

## 1. 为什么需要索引

FLAT 会把 Query 与集合中的向量逐个比较，属于精确暴力搜索。ANN（Approximate Nearest Neighbor）索引通过额外数据结构减少需要比较的候选数量，以搜索效率换取一定的召回率损失。

索引不是免费的：它需要构建时间、额外存储和内存，并且搜索参数会影响延迟与 Recall。

## 2. FLAT

- 不建立近似导航结构。
- 遍历所有候选向量，得到精确结果。
- 适合作为小规模数据或 ANN 对照基线。
- 数据量增长时搜索成本较高。

## 3. IVF_FLAT

IVF 将向量聚类到多个 Voronoi 分区。查询时先找到若干最近的聚类中心，只搜索这些分区中的向量。

常见参数：
- nlist：聚类单元数量，影响索引结构。
- nprobe：一次查询探测多少个聚类，越大通常 Recall 越高，但延迟也越高。

nprobe 过小可能漏掉真实近邻；nprobe 接近 nlist 时，搜索会逐渐接近全量扫描。

## 4. HNSW

HNSW 构建多层近邻图。上层图较稀疏，用于快速定位区域；下层图更密集，用于精细搜索。

常见参数：
- M：每个节点的最大连接数量，影响图规模和搜索质量。
- efConstruction：建图阶段的候选搜索范围，影响构建时间和图质量。
- ef：查询阶段的搜索范围，通常越大 Recall 越高，延迟也越高。

HNSW 通常适合内存充足、需要较高 Recall 和较低延迟的场景，但内存占用可能高于 IVF。

## 5. 如何选择

| 场景 | 候选方案 |
|---|---|
| 小数据集、建立精确基线 | FLAT |
| 需要通过聚类控制搜索范围 | IVF_FLAT |
| 内存充足、重视高 Recall | HNSW |
| 数据规模和硬件复杂 | 对多个索引做真实压测 |

不要只根据理论选择索引。应在自己的数据分布、过滤条件、Top-K 和硬件环境下测 Recall、P50/P95 延迟、内存和建索引耗时。

## 6. 项目实验建议

保留 FLAT 作为精确基线，使用同一批向量、Query 和过滤条件比较 IVF_FLAT / HNSW。记录 ANN 结果相对 FLAT 的 Recall@K，并分别调节 nprobe 或 ef。索引参数应与 Metric Type 和 Collection Schema 一起记录。

## 参考资料

- Milvus Index Explained：https://milvus.io/docs/index-explained.md
- Milvus In-memory Index：https://milvus.io/docs/index.md
