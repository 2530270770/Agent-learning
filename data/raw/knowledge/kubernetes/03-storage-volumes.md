# Kubernetes Volume 与持久化存储

> 整理自 Kubernetes 官方文档，面向中文检索实验的学习摘要。
> Source: https://kubernetes.io/docs/concepts/storage/volumes/
> License: Creative Commons Attribution 4.0 International (CC BY 4.0), see https://github.com/kubernetes/website/blob/main/LICENSE

## Volume 的作用

容器文件系统中的数据可能随着容器重建而丢失。Kubernetes Volume 为 Pod 中的容器提供共享或外部存储挂载机制。Volume 在 Pod 的 spec 中声明，再由 Pod 内的一个或多个容器通过 volumeMounts 挂载到各自的文件系统路径。Volume 的实际生命周期和数据持久性由具体卷类型决定。

## emptyDir 临时卷

emptyDir 在 Pod 被分配到节点时创建，初始为空。Pod 在该节点上运行期间，容器可以读写这个目录；同一 Pod 中的多个容器也可以挂载同一个 emptyDir 来共享文件。容器崩溃并被重启时，emptyDir 中的数据仍然保留；但当 Pod 从节点移除时，emptyDir 数据会被删除。因此 emptyDir 适合缓存、临时计算结果和容器间共享临时文件，不适合需要跨 Pod 保留的数据。

## PersistentVolume 与 PersistentVolumeClaim

PersistentVolume（PV）是集群中的一块存储资源，可以由管理员预先配置，也可以通过 StorageClass 动态供应。PersistentVolumeClaim（PVC）是用户对存储资源提出的申请，描述所需容量和访问模式等条件。Pod 可以引用 PVC 来使用匹配的持久化存储。PV 的生命周期独立于使用它的 Pod，因此适合需要在 Pod 替换后继续保留的数据。

## Volume 与 volumeMounts 的关系

Pod 的 volumes 字段定义可用卷及其来源；容器的 volumeMounts 字段决定把某个卷挂载到容器内的哪个路径。卷声明本身不会自动出现在容器文件系统中，必须通过 volumeMounts 指定挂载。多个容器可以挂载同一个 Pod Volume，也可以选择不同的 mountPath。
