# Zaiwu Architecture

## 定位

Zaiwu 面向“团队基础设施服务总仓”这个角色，而不是单一算法或单一业务项目。它的职责是统一承载那些会被多个项目复用、需要独立部署、需要长期运维的服务能力。

当前第一批纳入的是一组从历史服务体系迁移过来的能力。现在已经不仅完成迁移，还补上了第一版平台骨架，并进一步重整成 `platform / services / transports / ops` 四个主轴。

## 当前落地结构

```text
src/zaiwu/
├── platform/              # 平台底座：config / runtime / storage / jobs / registry
│   ├── config.py
│   ├── models.py
│   ├── observability.py
│   ├── runtime.py
│   ├── storage.py
│   ├── jobs/
│   └── registry/
├── services/              # 各基础设施服务的核心实现
│   └── <service>/
├── transports/            # 协议适配层
│   ├── http/
│   └── mcp/
└── ops/                   # 运维命令与守护入口
```

服务实现已经全部迁到 `services/`，协议入口已经迁到 `transports/`，不再保留旧包路径的兼容层。

## 推荐演进结构

```text
src/zaiwu/
├── platform/              # 平台共享内核
│   ├── config.py          # 配置装载、环境合并、schema 校验
│   ├── runtime.py         # 进程管理、服务注册、任务执行
│   ├── storage.py         # 文件/对象存储、缓存、TTL 管理
│   ├── jobs/              # 异步任务、队列、lease、reclaim
│   └── registry/          # 服务目录、契约、模型与运行时摘要
├── services/              # AI/infra 服务实现
├── transports/            # 面向 agent / 产品 / 程序的协议入口
├── connectors/            # 外部系统适配器：GitHub、飞书、云服务等
└── ops/                   # 运维脚本、部署入口、管理工具
```

## 为什么这样组织

- 先按“服务域”分目录，而不是按来源仓库分目录。这样未来不会出现 `embody_*`、`foo_*` 这种历史包袱继续扩散。
- 共享逻辑先抽稳定的底层，再沉淀到明确的新位置。现在服务共享配置放在 `services.common`，文件传输辅助放在 `transports.file_service`。
- `config/` 和 `docs/` 放在仓库根部，避免运行时代码和运维/架构资产混在一起。
- `tests/platform/` 覆盖契约、存储、任务和网关基础行为，`tests/smoke/` 保留对配置分层和服务装载的回归。

## 配置约定

推荐配置文件路径：`~/.zaiwu/config.toml`

推荐使用 namespaced 结构：

```toml
[models.global]
root = "~/.zaiwu/models"

[services.global]
storage_dir = "/tmp/zaiwu/files"

[gateway.global]
port = 8181

[services.unified]
port = 8080

[services.depth_anything3]
device = "cuda"

[environments.dev.gateway.global]
port = 8181
```

模型资产遵循“共享根目录 + 服务子目录”的约定。服务若未显式配置模型路径，会优先从 `<models.root>/<service>/...` 下推导默认位置。

为了减少迁移成本，当前加载器仍兼容旧的扁平结构：

```toml
[global]
storage_dir = "/tmp/zaiwu/files"

[depth_anything3]
device = "cuda"
```

## 近期抽取边界

已经落地的共享边界：

- 配置加载和多层覆盖规则
- 文件/制品存储与元数据管理
- 本地服务进程拉起与端口探测
- 健康报告和基础结构化日志
- 服务描述、模型目录、运行时摘要

下一阶段继续收敛的边界：

- 远端执行与调度
- 统一权限、配额、审计
- 更完整的 API 代理与服务编排
- 将高耗时 MCP 能力迁到统一任务模型

当前已经落下第一个样板：`services.depth_anything3` 在保留同步 MCP 工具的同时，新增了持久 job queue、后台 worker 消费、模型预热和 lease-based crash recovery。

## 架构原则

- 明确边界优先于路径兼容
- 默认单仓管理，避免基础设施代码散落在业务仓
- 每个服务域都要有统一启动方式、统一配置协议、统一观测面
- 任何共享模块都要先在一个域内成熟，再抽成跨域核心组件
