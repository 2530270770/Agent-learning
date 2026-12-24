# Kubernetes Ingress 流量入口

## 核心概念

Ingress 定义集群外部 HTTP/HTTPS 流量如何路由到集群内 Service。Ingress 资源本身通常需要 Ingress Controller 才能真正执行路由规则。

## 实现要点与工程实践

需要区分 Ingress API 对象与 Controller 实现。TLS Secret、Host、Path 和后端 Service 配置应保持一致，并验证路径匹配优先级。

## 与 RAG Knowledge Agent 的联系

该主题可以作为知识库 Agent 的独立知识点。设计时应明确职责边界、配置项、失败语义和观测指标，并通过小规模实验验证，而不是仅凭理论判断是否引入。

## 建议验证

- 覆盖正常路径、边界条件和异常路径。
- 记录输入数据版本、配置、结果质量与延迟。
- 将实验结果与当前基线对比，保留可复现的配置。

## 参考资料

- 官方文档：https://kubernetes.io/docs/concepts/services-networking/ingress/
