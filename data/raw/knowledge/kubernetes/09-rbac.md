# Kubernetes RBAC 权限控制

## 核心概念

RBAC 使用 Role、ClusterRole、RoleBinding 和 ClusterRoleBinding 管理 API 资源访问权限。Role 限定命名空间范围，ClusterRole 可描述集群级资源或跨命名空间权限集合。

## 实现要点与工程实践

遵循最小权限原则，避免给应用 ServiceAccount 绑定 cluster-admin。权限排查可结合 kubectl auth can-i 验证实际授权结果。

## 与 RAG Knowledge Agent 的联系

该主题可以作为知识库 Agent 的独立知识点。设计时应明确职责边界、配置项、失败语义和观测指标，并通过小规模实验验证，而不是仅凭理论判断是否引入。

## 建议验证

- 覆盖正常路径、边界条件和异常路径。
- 记录输入数据版本、配置、结果质量与延迟。
- 将实验结果与当前基线对比，保留可复现的配置。

## 参考资料

- 官方文档：https://kubernetes.io/docs/reference/access-authn-authz/rbac/
