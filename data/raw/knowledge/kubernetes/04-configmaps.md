# Kubernetes ConfigMap 配置管理

> 整理自 Kubernetes 官方文档，面向中文检索实验的学习摘要。
> Source: https://kubernetes.io/docs/concepts/configuration/configmap/
> License: Creative Commons Attribution 4.0 International (CC BY 4.0), see https://github.com/kubernetes/website/blob/main/LICENSE

## ConfigMap 是什么

ConfigMap 是 Kubernetes API 对象，用于以键值对形式保存非机密配置数据。它可以把环境相关配置从容器镜像中分离出来，使同一个镜像能够在开发、测试和生产等不同环境中复用。ConfigMap 不适合保存密码、令牌或密钥等敏感信息；这类数据应使用 Secret，并结合相应的安全控制。

## ConfigMap 的数据如何注入 Pod

Pod 可以通过多种方式使用 ConfigMap：将键值对作为容器环境变量；把 ConfigMap 的键作为命令行参数的值；或者把 ConfigMap 作为 Volume 挂载到容器文件系统中。使用 Volume 时，ConfigMap 中的数据项通常会呈现为目录下的文件。选择哪种方式取决于应用读取配置的方式，以及配置是否需要以文件形式提供。

## ConfigMap 与容器镜像解耦

如果把环境配置直接写入镜像，环境变化时就可能需要重新构建镜像。ConfigMap 将配置和镜像解耦，同一个镜像可以在不同环境中配合不同 ConfigMap 运行。它主要用于非敏感配置，例如应用运行模式、功能开关和非秘密的服务地址。

## ConfigMap 的限制与注意事项

ConfigMap 不是秘密管理机制，不应存放密码、访问令牌或私钥。ConfigMap 通过环境变量注入时，运行中的进程不会因为 ConfigMap 更新而自动改变已有环境变量；以 Volume 方式挂载时，文件更新行为也需要结合应用是否重新读取文件来考虑。应用应明确配置更新策略，不能假设所有使用方式都会立即热更新。
