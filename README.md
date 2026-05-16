# Zaiwu（载物）

Zaiwu 是团队基础设施服务总仓。当前版本已经从单纯迁移旧服务集合，推进到“平台底座第一版”：补齐了共享内核、服务注册、API 网关、任务系统、制品存储和运维入口的基础骨架。

## 当前范围

- 已将核心平台代码收敛到 `src/zaiwu/platform/`
- 已将各基础设施服务核心实现收敛到 `src/zaiwu/services/`
- 已将 HTTP / MCP 协议入口收敛到 `src/zaiwu/transports/`
- 默认运行目录统一到 `~/.zaiwu` 与 `/tmp/zaiwu`
- 配置支持 `global / domain / service / environment` 四层加载；服务配置统一使用 `[services.*]`
- 共享模型目录统一由 `[models.global].root` 管理，服务默认从该目录下推导本地模型路径
- 网关提供 worker 运维面板：`GET /workers`，支持直接编辑服务配置

## 当前目录

```text
.
├── config/
│   └── zaiwu.example.toml
├── docs/
│   ├── architecture.md
│   └── roadmap.md
├── src/
│   └── zaiwu/
│       ├── platform/      # 配置/运行时/存储/任务/注册表底座
│       ├── services/      # 各基础设施服务的核心实现
│       ├── transports/    # HTTP / MCP 等协议适配层
│       ├── ops/           # 运维与诊断 CLI
│       └── ...
└── tests/
    ├── platform/
    └── smoke/
```

## 组织原则

- 服务优先放进 `src/zaiwu/services/*`：平台会扫描服务目录并为未显式登记的服务自动补一份默认 `Service Descriptor`
- 显式元数据优先：需要自定义 `service_id`、端口、tags、required_config_key` 时，在服务包 `__init__.py` 里声明 `SERVICE_METADATA`
- API + MCP 双入口：程序与产品走 API，智能体和工具走 MCP，共用底层注册、任务和存储能力
- 混合部署优先：默认兼容本地开发、GPU 宿主机和后续远端执行

## 快速开始

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
mkdir -p ~/.zaiwu
cp config/zaiwu.example.toml ~/.zaiwu/config.toml
zaiwu-gateway --config ~/.zaiwu/config.toml
zaiwu-ops reconcile --config ~/.zaiwu/config.toml
# 如果希望平台持续保活服务：
# zaiwu-ops supervise --config ~/.zaiwu/config.toml
zaiwu-ops doctor --config ~/.zaiwu/config.toml
```

如果只想单独启动某个服务，也可以使用对应脚本，例如 `zaiwu-depth`、`zaiwu-sam2`、`zaiwu-gotrack`。如果想查看当前平台服务目录，可以运行 `zaiwu-ops catalog`。

`services.sam3d` 对象重建需要额外的 SAM3D 运行依赖，建议在对应 worker 环境里安装：

```bash
pip install -e '.[sam3d]'
```

这个 extra 会显式安装 `vtk`，避免 SAM3D Objects 的 Hydra target 在加载 `pyvista/vtkmodules` 时失败。

## 已实现的第一版平台能力

- `zaiwu.platform.config`：统一四层配置加载
- `zaiwu.platform.storage`：统一制品存储与元数据 sidecar
- `zaiwu.platform.registry`：服务目录、模型目录、运行时摘要与契约校验
- `zaiwu.platform.registry.discovery`：扫描 `src/zaiwu/services/*` 自动发现新服务
- `zaiwu.platform.jobs`：可注册 handler 的异步任务管理器
- `zaiwu.transports.http.gateway`：`services / jobs / artifacts / models / runtimes` HTTP 资源接口
- `zaiwu.platform.service_manager`：根据配置和策略自动拉起、保活、展示服务状态
- `zaiwu.transports.http.gateway`：内置 worker 运维面板，可查看状态、日志，执行 start / stop / restart，并直接编辑 `services.*` 配置
- `zaiwu.transports.mcp.unified`：注册表驱动的 MCP 聚合入口
- `zaiwu.services.depth_anything3`：首个“常驻 worker + 持久队列”样板，支持同步工具、异步提交和后台持续消费
- 所有服务实现统一位于 `zaiwu.services.*`，不再保留旧兼容导入层

## 自动发现与自动拉起

- 平台启动时会先加载静态目录，再扫描 `src/zaiwu/services/*`
- 目录下只要存在 `server.py`，就会被识别为可发现服务
- 如果服务包 `__init__.py` 定义了 `SERVICE_METADATA = {...}`，会用它覆盖默认的 `service_id`、运行模块、端口、`tags` 等元数据
- `zaiwu-ops reconcile` 会按配置检查哪些服务应该运行，并自动拉起缺失服务
- `zaiwu-ops supervise` 会持续执行 reconcile，让服务崩溃后自动恢复
- `/workers` 运维面板会同时展示已运行、未启动和孤儿 worker，并支持直接启停

## 模型目录约定

- 平台统一模型根目录在 `[models.global].root`
- 如果服务没有显式配置模型路径，Zaiwu 会优先在 `<models.root>/<service>/...` 下查找约定好的默认位置
- 下载脚本现在也默认把资产写到同一个根目录下
- 对需要显式资产的服务，只有当默认文件或目录真实存在时，平台才会把它视为“已配置好”并参与自动拉起

常见默认位置：

- `depth_anything3`：`<models.root>/depth_anything3/DA3MONO-LARGE`
- `streamsplat`：`<models.root>/streamsplat/streamsplat.safetensors`
- `sam3`：`<models.root>/sam3/sam3.pt`
- `sam3d`：`<models.root>/sam3d`
- `grounding_dino`：`<models.root>/grounding_dino/base`
- `sam2`：`<models.root>/sam2/large/sam2.1_hiera_large.pt`
- `vggt`：`<models.root>/vggt/VGGT-1B`
- `gotrack`：`<models.root>/gotrack/gotrack`

最常用的策略有两种：

- 手工启动：默认推荐，在 `[services.global]` 里保持 `autostart_policy = "manual"`，平台启动后从 `/workers` 面板点 `Start`
- 显式自启动：只给确实需要常驻的服务写 `autostart = true`

## 运维面板配置编辑

- `/workers` 上每个服务卡片都带 `Edit Config`
- 面板会读取当前的 `[services.<service>]` section，并展示合并后的 effective config
- 保存时会直接回写 `~/.zaiwu/config.toml` 或当前 `--config` 指定文件
- 支持 `Save` 和 `Save & Restart` 两种操作
- 页面顶部会展示当前 GPU 利用率和显存占用，方便判断是否还有余量再手工拉起新服务
- 当前面板编辑的是服务 section，本轮没有开放 `gateway.*`、`jobs.*`、`ops.*` 的通用配置编辑

## 单端口接入

- 对外统一只开放 `gateway` 一个端口，例如 `6006`
- 外部文件上传统一走 `POST /upload?filename=<name>`
- 外部文件下载统一走 `GET /download/{file_id}`
- 外部任务提交统一走 `POST /api/v1/jobs`
- 内部 worker 端口只用于本机 supervisor / 服务间依赖调用，不应被外部客户端直接访问
- 如果希望各服务的 `file_info()` 也返回网关地址，请在 `[services.global]` 配置 `public_base_url = "http://<host>:<gateway-port>"`

## 队列样板

`depth_anything3` 现在既保留原有同步工具，也新增了后台队列模式：

- MCP 工具：`estimate_from_video_async`、`estimate_from_dir_async`、`depth_job_status`
- API 提交：`POST /api/v1/jobs`，handler 使用 `services.depth_anything3.estimate_from_video` 或 `services.depth_anything3.estimate_from_dir`
- 常驻 worker：服务进程启动后会持续轮询 `job_state_dir`，复用已经驻留内存的模型处理新任务
- 崩溃恢复：由 supervisor 负责拉起服务；worker 会重新 claim 过期 lease 的未完成任务

模型下载脚本默认也会使用 `[models.global].root`，例如 `zaiwu-sam2-download --config ~/.zaiwu/config.toml`。

可用的运维命令：

```bash
python3 -m zaiwu.transports.mcp.mcp_manager start depth_anything3 --port 19001
python3 -m zaiwu.transports.mcp.mcp_manager status
zaiwu-ops workers --run-dir /tmp/zaiwu/runs/services
zaiwu-ops reconcile --config ~/.zaiwu/config.toml
# 持续保活
# zaiwu-ops supervise --config ~/.zaiwu/config.toml
```

## 下一步

- 把 `streamsplat`、`vggt`、`wildgs_slam` 等高耗时 MCP 能力按同样模式迁到 `jobs` 统一任务模型
- 为 `gateway` 增加鉴权、审计、限流和更完整的服务代理能力
- 增加远端执行后端与资源画像调度
- 继续扩展新的服务域，而不是把公共服务散落回业务仓

更多规划见 [docs/architecture.md](/Users/sun/Projects/Gezhi/Zaiwu/docs/architecture.md) 和 [docs/roadmap.md](/Users/sun/Projects/Gezhi/Zaiwu/docs/roadmap.md)。
