# Kubernetes Deployment 与滚动更新

## 核心概念

Deployment 管理无状态 Pod 副本，并通过 ReplicaSet 实现期望副本数的协调。更新镜像或 Pod Template 后，Deployment 会创建新的 ReplicaSet，并按滚动更新策略逐步替换旧 Pod。

## 实现要点与工程实践

maxSurge 和 maxUnavailable 控制更新期间额外副本数与不可用副本数。发布前应配置 Readiness Probe，并准备 rollout status、暂停、恢复和回滚操作。

## 与 RAG Knowledge Agent 的联系

该主题可以作为知识库 Agent 的独立知识点。设计时应明确职责边界、配置项、失败语义和观测指标，并通过小规模实验验证，而不是仅凭理论判断是否引入。

## 建议验证

- 覆盖正常路径、边界条件和异常路径。
- 记录输入数据版本、配置、结果质量与延迟。
- 将实验结果与当前基线对比，保留可复现的配置。

## 参考资料

- 官方文档：https://kubernetes.io/docs/concepts/workloads/controllers/deployment/
