# Kubernetes 深度技术手册：工作负载、网络、存储与生产运维

## 1. Kubernetes 的核心模型

Kubernetes 是容器编排平台。它通过声明式 API 描述期望状态，再由控制器持续观察当前状态并进行协调。用户提交 Deployment 副本数为 3，控制器会尝试让集群中的实际 Pod 数量达到期望值。若 Pod 崩溃或节点不可用，控制器会根据调度和策略创建替代实例。

Kubernetes 不是简单的容器启动器。它包含 API Server、etcd、Scheduler、Controller Manager、kubelet、kube-proxy 或等价数据平面组件，以及各种控制器和插件。理解控制面和数据面的职责，有助于排查“资源对象存在但服务不可访问”等问题。

## 2. Pod 与容器

Pod 是 Kubernetes 调度的最小单位。一个 Pod 可以包含一个或多个容器，这些容器共享网络命名空间和可配置的存储卷。Pod 内容器通常通过 localhost 通信。多容器 Pod 适用于强耦合的 Sidecar、日志代理或辅助进程，不应仅为了方便就把无关服务放在同一个 Pod。

Pod IP 通常不是稳定的服务地址。Pod 被重建后 IP 可能变化，因此业务访问通常通过 Service。容器重启与 Pod 重建也不同：容器进程崩溃可能由 kubelet 在同一 Pod 中重启；Pod 被删除或驱逐后，控制器可能创建新的 Pod。

## 3. Deployment、ReplicaSet 与滚动更新

Deployment 管理无状态应用的期望副本数和发布策略。Deployment 通常创建 ReplicaSet，ReplicaSet 负责维持指定数量的 Pod。滚动更新逐步创建新版本 Pod 并缩减旧版本 Pod，以降低发布过程中的服务中断。

maxSurge 控制更新期间允许超过期望副本数的数量或比例；maxUnavailable 控制更新期间允许不可用的副本数。参数设置需要结合容量和可用性目标。若新版本启动失败，Readiness Probe 无法通过，滚动更新可能暂停，避免把未就绪实例加入服务流量。

回滚需要保留可用的历史 ReplicaSet 和镜像版本。镜像应尽量使用不可变 tag 或 digest，避免同一个 tag 指向不同内容导致环境不一致。

## 4. Service 与集群网络

Service 为一组 Pod 提供稳定访问入口。Selector 选择后端 Pod，EndpointSlice 等资源记录可用后端。ClusterIP 适用于集群内部访问；NodePort 暴露节点端口；LoadBalancer 通常依赖云厂商或外部负载均衡实现。

Service 能否转发流量不仅取决于对象是否创建，还取决于 selector 是否匹配、Pod 是否 Ready、端口映射是否正确以及网络插件是否正常。排查时应检查 Service selector、EndpointSlice、Pod labels、targetPort 和容器监听地址。

DNS 通常为 Service 提供集群内域名。应用应使用 Service DNS，而不是把 Pod IP 写死在配置中。NetworkPolicy 可以限制 Pod 网络流量，但是否生效取决于网络插件是否支持。

## 5. Ingress 与 Gateway

Ingress 提供 HTTP/HTTPS 入口规则，但需要 Ingress Controller 才能实际处理流量。Ingress 对象本身只是声明。Gateway API 提供更丰富的网关和路由模型。选择哪种方案要考虑集群发行版、Controller 能力、TLS 管理和组织的流量治理需求。

对外服务还应考虑认证、限流、WAF、证书更新、请求体大小和超时。Ingress 配置正确不代表后端应用一定健康，仍需检查 Service 和 Endpoint。

## 6. ConfigMap、Secret 与配置更新

ConfigMap 保存非敏感配置，Secret 保存敏感数据。Secret 的编码不等于加密，生产环境应配置静态加密、RBAC 和外部密钥管理。不要把密码、Token 或证书私钥写入普通 ConfigMap。

ConfigMap 以环境变量注入后，进程通常不会自动获得新值；以 Volume 挂载时，文件更新也不意味着应用自动重新加载。需要明确配置刷新机制，或通过滚动重启让新配置生效。

## 7. Storage：PV、PVC 与 StorageClass

容器文件系统生命周期与 Pod 生命周期相关，不适合保存需要长期保留的数据。PersistentVolume 表示可持久化存储资源；PersistentVolumeClaim 表示工作负载对存储的申请；StorageClass 描述动态供应策略。

ReadWriteOnce、ReadOnlyMany、ReadWriteMany 等访问模式描述卷可被怎样挂载，但具体语义取决于存储插件。数据库类工作负载需要关注延迟、吞吐、持久化、备份和故障恢复。不能仅因为 PVC Bound 就认为数据已经安全备份。

## 8. Liveness、Readiness 与 Startup Probe

Liveness Probe 用于判断容器是否需要重启；Readiness Probe 用于判断实例是否可以接收流量；Startup Probe 用于给启动较慢的应用提供初始化窗口。三者目的不同，不应全部配置成相同路径和阈值。

Readiness 失败通常意味着实例暂时不接收 Service 流量，但不一定重启容器。Liveness 失败可能触发重启。若 Liveness 配置过于激进，服务在高负载或初始化阶段可能反复重启，形成故障放大。

## 9. HPA 与资源管理

HPA 根据 CPU、内存或自定义指标调整副本数。若使用 CPU 利用率，需要设置合理的 requests，否则指标计算可能不符合预期。HPA 不是瞬时扩容机制，指标采集、控制循环和 Pod 启动都需要时间。

Requests 用于调度资源预留和部分 QoS 计算；Limits 限制容器资源使用。CPU 超限通常表现为节流；内存超限可能导致 OOMKill。AI 推理服务还需要关注 GPU 资源、模型加载时间和显存容量。扩容 Pod 数量并不必然提升吞吐，可能受 GPU 数量、模型并发和下游数据库限制。

## 10. RBAC 与安全

RBAC 通过 Role、ClusterRole、RoleBinding 和 ClusterRoleBinding 控制 API 权限。权限应遵循最小权限原则，避免给应用 ServiceAccount 过大的集群管理权限。Pod 安全还涉及镜像来源、非 root 用户、只读根文件系统、Capabilities、网络策略和 Secret 管理。

## 11. 生产排障方法

先确认资源对象状态，再逐层检查控制器、Pod、容器、网络和依赖。常用排查对象包括 Deployment、ReplicaSet、Pod、Service、EndpointSlice、Ingress、PVC、Events 和 Node。不要只看 Pod Running：Running 不等于 Ready，也不代表应用业务接口正常。

发布故障时检查新 ReplicaSet、Pod Events、镜像拉取、启动日志、Probe 和资源限制。服务访问故障时检查 DNS、Service selector、EndpointSlice、NetworkPolicy 和目标端口。存储故障时检查 PVC 状态、StorageClass、CSI 插件和挂载事件。

## 12. AI 应用部署模式

AI 应用可能拆分为 API、Agent Worker、Embedding Worker、Reranker、模型推理服务和数据服务。不同组件资源特征不同：API 偏 I/O，Embedding 可能偏 CPU/GPU，LLM 推理通常显存和计算密集，Milvus 依赖内存、磁盘和网络。应按组件特征设置 requests、limits、HPA 和节点选择策略。

有状态组件如 PostgreSQL、Milvus、Redis 需要持久化、备份、恢复和升级策略。生产环境不应把“容器重启后能起来”当作完整可靠性保障。需要演练节点故障、存储故障、滚动升级和数据恢复。
