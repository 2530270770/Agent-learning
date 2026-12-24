# Kubernetes Liveness、Readiness 与 Startup Probe

## 核心概念

Liveness Probe 判断容器是否需要重启；Readiness Probe 判断 Pod 是否可以接收流量；Startup Probe 为启动较慢的应用提供初始化保护。三者解决的问题不同，不能用一个探针替代全部。

## 实现要点与工程实践

Liveness 失败会触发重启，配置过于激进可能导致重启循环；Readiness 失败通常只会让 Pod 暂时退出 Service 端点。探针应检查应用真实可服务状态。

## 与 RAG Knowledge Agent 的联系

该主题可以作为知识库 Agent 的独立知识点。设计时应明确职责边界、配置项、失败语义和观测指标，并通过小规模实验验证，而不是仅凭理论判断是否引入。

## 建议验证

- 覆盖正常路径、边界条件和异常路径。
- 记录输入数据版本、配置、结果质量与延迟。
- 将实验结果与当前基线对比，保留可复现的配置。

## 参考资料

- 官方文档：https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/
