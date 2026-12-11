# Kubernetes Service 与服务发现

> 整理自 Kubernetes 官方文档，面向中文检索实验的学习摘要。
> Source: https://kubernetes.io/docs/concepts/services-networking/service/
> License: Creative Commons Attribution 4.0 International (CC BY 4.0), see https://github.com/kubernetes/website/blob/main/LICENSE

## Service 解决什么问题

Pod 是可替换的对象，Pod 创建和销毁时其 IP 地址可能变化。若客户端直接依赖某个 Pod IP，后端 Pod 发生变化就会导致访问不稳定。Service 为一组逻辑上相同的后端 Pod 提供稳定的访问入口，使客户端不必跟踪每个 Pod 的生命周期和地址变化。

## Service 如何选择后端 Pod

Service 通常通过 selector 中的标签选择器匹配 Pod。例如 selector 设置为 app: web 时，带有同样标签的 Pod 会成为该 Service 的候选后端。Kubernetes 控制面会根据匹配结果维护 EndpointSlice 等后端端点信息。若 selector 与 Pod 标签不匹配，Service 就不会得到预期的后端 Pod。

## Service 的端口字段

Service 常见端口字段包括 port、targetPort 和 nodePort。port 是 Service 暴露的端口，targetPort 是流量转发到后端 Pod 时使用的目标端口；targetPort 可以是数字端口，也可以是容器声明的命名端口。NodePort 类型还会在每个节点上开放一个端口，使集群外部能够通过节点地址和该端口访问 Service。

## 常见 Service 类型

ClusterIP 是默认类型，为 Service 分配集群内部可访问的虚拟 IP。NodePort 在 ClusterIP 能力基础上通过节点端口暴露服务。LoadBalancer 通常与云提供商或外部负载均衡器集成，为服务提供外部负载均衡入口。选择哪种类型取决于服务是否只需集群内访问，以及是否需要从集群外部访问。
