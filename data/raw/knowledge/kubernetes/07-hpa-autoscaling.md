# Kubernetes Horizontal Pod Autoscaler

## 核心概念

HPA 根据 CPU、内存或自定义指标动态调整 Deployment 或 StatefulSet 的副本数。控制器周期性读取指标并计算期望副本数，以适应负载变化。

## 实现要点与工程实践

CPU 指标依赖正确的 requests 配置；扩容存在指标采集和 Pod 启动延迟。应设置 minReplicas、maxReplicas 和行为策略，避免频繁抖动。

## 与 RAG Knowledge Agent 的联系

该主题可以作为知识库 Agent 的独立知识点。设计时应明确职责边界、配置项、失败语义和观测指标，并通过小规模实验验证，而不是仅凭理论判断是否引入。

## 建议验证

- 覆盖正常路径、边界条件和异常路径。
- 记录输入数据版本、配置、结果质量与延迟。
- 将实验结果与当前基线对比，保留可复现的配置。

## 参考资料

- 官方文档：https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/
