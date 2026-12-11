# Kubernetes Pod 与工作负载

> 整理自 Kubernetes 官方文档，面向中文检索实验的学习摘要。
> Source: https://kubernetes.io/docs/concepts/workloads/pods/
> License: Creative Commons Attribution 4.0 International (CC BY 4.0), see https://github.com/kubernetes/website/blob/main/LICENSE

## Pod 是什么

Pod 是 Kubernetes 中最小的可部署计算单元。一个 Pod 可以包含一个或多个紧密协作的容器，这些容器共享网络命名空间和存储卷，并且会被调度到同一台节点上运行。最常见的模式是一个 Pod 运行一个应用容器；只有当多个容器确实需要共同组成一个服务单元时，才应考虑把它们放进同一个 Pod。

## Pod 的生命周期与临时性

Pod 是相对短暂、可替换的对象，不应把 Pod 理解成一个长期稳定的虚拟机。Pod 被调度到节点后，会持续运行，直到执行完成、对象被删除、因资源不足被驱逐，或者所在节点发生故障。容器在 Pod 内重启不等于 Pod 本身重启；Pod 是承载一个或多个容器的运行环境。

## Pod 的网络与存储共享

Pod 内的容器共享网络命名空间，因此共享 Pod 的 IP 地址和端口空间；同一 Pod 内的容器可以通过 localhost 通信。Pod 还可以声明共享 Volume，多个容器都能访问这些卷。Volume 可以让数据在 Pod 内某个容器重启时继续存在，但是否能跨 Pod 生命周期持久保存取决于卷类型。

## 工作负载控制器

实际应用中通常不直接创建单个 Pod，而是使用 Deployment、StatefulSet、DaemonSet、Job 等工作负载控制器管理 Pod。控制器根据声明式配置维持期望状态，例如在 Pod 故障或副本数量不足时创建替代 Pod。需要多个副本时，应由控制器管理副本，而不是把多个容器塞进同一个 Pod 来实现复制。
