"""
Unified Zaiwu MCP Server — proxy architecture.

Reads the TOML config file, starts each configured sub-service as an
independent background process (SSE transport on auto-assigned localhost
ports), then proxies every MCP tool call through to the right sub-service.

Sub-services share the same ``storage_dir``. Unified no longer starts a
separate file HTTP server or use a standalone ``file_port``.

Architecture::

    [AI Client]
         ↕  MCP (stdio or SSE)
    [zaiwu-unified]          ← this server
         ↕  MCP/SSE  (localhost internal ports)
    depth_anything3        :19001   always started
    streamsplat            :19002   if [services.streamsplat].checkpoint_path is set
    sam3d                  :19003   if [services.sam3d].workspace_dir is set
    sam3                   :19004   if [services.sam3].model_path is set
    grounding_dino         :19005+  if [services.grounding_dino].model_name is set
    sam2                   :19006+  if [services.sam2].checkpoint is set
    grounding_dino_sam2    :19007+  if [services.grounding_dino_sam2].enabled + both grounding_dino & sam2 running
    mv_sam3d               :19008+  if [services.mv_sam3d].mv_sam3d_repo is set
    seg2track_sam2         :19009+  if [services.seg2track_sam2].enabled + grounding_dino running
    wildgs_slam            :19010+  if [services.wildgs_slam].droid_pretrained is set
    mesh4d                 :19011+  if [services.mesh4d].ckpt_path is set
    gotrack                :19012+  if [services.gotrack].enabled is true

Usage::

    # Start all services defined in the config file over SSE
    zaiwu-unified --config ~/.zaiwu/config.toml --port 8080

    # stdio transport (no --port)
    zaiwu-unified --config ~/.zaiwu/config.toml
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Async: discover tools and register proxy handlers
# ---------------------------------------------------------------------------

def _register_proxy_tool(unified: Any, name: str, desc: str, proxy_fn: Any, input_schema: dict) -> None:
    """Register a proxy tool using the sub-service's original inputSchema.

    FastMCP cannot generate a correct schema from ``**kwargs``, so we build the
    Tool object manually and inject it into the tool manager directly.
    """
    from pydantic import ConfigDict
    from mcp.server.fastmcp.tools.base import Tool as _MCPTool
    from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata, ArgModelBase

    # A passthrough ArgModel that accepts any extra fields and forwards them all.
    class _Passthrough(ArgModelBase):
        model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

        def model_dump_one_level(self) -> dict:
            return dict(self.model_extra or {})

    _Passthrough.__name__ = f"{name}Arguments"

    tool_obj = _MCPTool(
        fn=proxy_fn,
        name=name,
        description=desc,
        parameters=input_schema,
        fn_metadata=FuncMetadata(arg_model=_Passthrough),
        is_async=True,
        context_kwarg=None,
    )
    unified._tool_manager._tools[name] = tool_obj


async def _mount_service(
    unified: Any,
    sse_url: str,
    rename: dict[str, str],
) -> list[str]:
    """Connect to a running sub-service via MCP/SSE, list its tools, and
    register an async proxy handler for each one in *unified*."""
    from mcp.client.session import ClientSession
    from mcp.client.sse import sse_client

    # Discover tools and their schemas
    async with sse_client(sse_url, sse_read_timeout=1200) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            response = await session.list_tools()

    mounted: list[str] = []
    for tool in response.tools:
        orig_name = tool.name
        new_name = rename.get(orig_name)
        if new_name is None:
            continue

        desc = (tool.description or "").strip()

        # Extract the input schema (dict or Pydantic model depending on mcp version)
        raw_schema = tool.inputSchema
        input_schema: dict = (
            raw_schema.model_dump() if hasattr(raw_schema, "model_dump") else dict(raw_schema)
        )

        # Build a closure that forwards to the sub-service on each call.
        def _make_proxy(url: str, name: str):
            async def _proxy(**kwargs: Any) -> Any:
                from mcp.client.session import ClientSession
                from mcp.client.sse import sse_client
                async with sse_client(url, sse_read_timeout=1200) as (r, w):
                    async with ClientSession(r, w) as s:
                        await s.initialize()
                        result = await s.call_tool(name, kwargs)
                if result.isError:
                    # Extract error text and re-raise so callers see a proper error
                    err_text = ""
                    if result.content:
                        err_text = getattr(result.content[0], "text", str(result.content))
                    raise RuntimeError(f"Sub-service '{name}' error: {err_text}")
                if result.content:
                    text = getattr(result.content[0], "text", None)
                    if text is not None:
                        try:
                            return json.loads(text)
                        except json.JSONDecodeError:
                            return text
                return {}
            _proxy.__name__ = new_name
            return _proxy

        proxy_fn = _make_proxy(sse_url, orig_name)
        _register_proxy_tool(unified, new_name, desc, proxy_fn, input_schema)
        mounted.append(new_name)

    return mounted


# ---------------------------------------------------------------------------
# Server factory
# ---------------------------------------------------------------------------

def create_mcp_server(
    config_path: str = "~/.zaiwu/config.toml",
    port: int | None = None,
    host: str = "127.0.0.1",
    base_service_port: int = 19001,
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 500,
) -> Any:
    """Start sub-services from config and return a proxying FastMCP instance."""
    from mcp.server.fastmcp import FastMCP
    from zaiwu.platform.config import DEFAULT_SERVICE_DOMAIN
    from zaiwu.platform.model_paths import service_required_config_available
    from zaiwu.platform.observability import build_health_report
    from zaiwu.platform.runtime import find_free_port, launch_supervisor_process, wait_for_port
    from zaiwu.services.common.config import load_service_config
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes
    from zaiwu.platform.registry import build_default_registry

    cfg_path = str(Path(config_path).expanduser().resolve())
    unified_cfg = load_service_config(cfg_path, "unified")
    registry = build_default_registry()

    _port = port if port is not None else unified_cfg.get("port")
    _host = unified_cfg.get("host", host)
    _base = unified_cfg.get("base_service_port", base_service_port)
    _storage_dir = unified_cfg.get("storage_dir", storage_dir)
    _max_upload_mb = unified_cfg.get("max_upload_mb", max_upload_mb)

    kwargs: dict[str, Any] = {}
    if _port is not None:
        kwargs["port"] = _port
        kwargs["host"] = _host

    unified = FastMCP("zaiwu", **kwargs)

    # Set up the unified file service; mount HTTP routes on the MCP port
    file_svc = FileService(_storage_dir, _max_upload_mb)
    http_url: str | None = None
    if _port is not None:
        register_http_routes(unified, file_svc)
        http_url = f"http://{_host}:{_port}"
    register_file_tools(unified, file_svc, http_url)
    run_dir = Path("/tmp/zaiwu/runs/unified")
    log_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    procs: list[Any] = []
    enabled: list[str] = []
    next_port = _base
    # Track allocated ports by full service_id so dependent services can find upstreams.
    service_ports: dict[str, int] = {}

    for descriptor in registry.iter_launchable_services(domain=DEFAULT_SERVICE_DOMAIN):
        runtime = descriptor.runtime
        if runtime is None:
            continue
        service = descriptor.service_id.split(".", 1)[1]
        svc_cfg = load_service_config(cfg_path, service)
        required_key = runtime.required_config_key
        if required_key is not None and not service_required_config_available(
            service,
            required_key,
            svc_cfg.get(required_key),
            config_path=cfg_path,
        ):
            logger.info(
                "Skipping %s (no %r in %s config).",
                descriptor.service_id,
                required_key,
                service,
            )
            continue

        missing_deps = [
            dependency_id
            for dependency_id in runtime.dependency_url_args
            if dependency_id not in service_ports
        ]
        if missing_deps:
            logger.info(
                "Skipping %s (waiting on dependencies: %s).",
                descriptor.service_id,
                missing_deps,
            )
            continue

        internal_port = find_free_port(next_port)
        next_port = internal_port + 1

        venv = svc_cfg.get("venv")
        extra_args: list[str] = []
        for dependency_id, arg_name in runtime.dependency_url_args.items():
            dependency_port = service_ports[dependency_id]
            extra_args.extend([arg_name, f"http://127.0.0.1:{dependency_port}/sse"])

        proc = launch_supervisor_process(
            label=service,
            module=runtime.module,
            args=[
                "--config",
                cfg_path,
                "--port",
                str(internal_port),
                "--host",
                "127.0.0.1",
                "--storage-dir",
                _storage_dir,
                *extra_args,
            ],
            run_dir=str(run_dir),
            log_dir=str(log_dir),
            ready_port=internal_port,
            venv=venv,
            env=os.environ.copy(),
        )
        procs.append(proc)

        if not wait_for_port(internal_port, timeout=120):
            logger.warning("%s did not become ready on port %d; skipping.", descriptor.service_id, internal_port)
            proc.terminate()
            continue

        sse_url = f"http://127.0.0.1:{internal_port}/sse"
        try:
            mounted = asyncio.run(_mount_service(unified, sse_url, runtime.tool_rename))
        except Exception:
            logger.exception("Failed to mount tools from %s (%s).", descriptor.service_id, sse_url)
            continue

        if mounted:
            enabled.append(service)
            service_ports[descriptor.service_id] = internal_port
            logger.info("%s: %d tools proxied via %s", descriptor.service_id, len(mounted), sse_url)

    # Shut down sub-services when the unified server exits
    def _shutdown() -> None:
        logger.info("Stopping %d sub-service(s)…", len(procs))
        for p in procs:
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                pass

    import atexit
    atexit.register(_shutdown)

    _enabled = list(enabled)
    enabled_ids = sorted(service_ports.keys())

    if _port is not None:
        from starlette.requests import Request
        from starlette.responses import JSONResponse, Response

        @unified.custom_route("/readyz", methods=["GET"])
        async def _ready(request: Request) -> Response:
            checks = [
                {
                    "name": "registry",
                    "ok": True,
                    "service_count": len(registry.list_services(domain=DEFAULT_SERVICE_DOMAIN)),
                },
                {"name": "file_service", "ok": file_svc.storage_dir.exists(), "storage_dir": str(file_svc.storage_dir)},
                {"name": "mounted_services", "ok": bool(enabled_ids), "enabled": enabled_ids},
            ]
            return JSONResponse(
                build_health_report(
                    service_id="zaiwu.unified",
                    owner="team-infra",
                    checks=checks,
                    extras={"transport": "sse"},
                )
            )

    @unified.tool()
    def zaiwu_info() -> dict[str, Any]:
        """Return the list of running sub-services and all proxied tool names."""
        tm = getattr(unified, "_tool_manager", None)
        tools = sorted(getattr(tm, "_tools", {}).keys()) if tm else []
        return {
            "name": "zaiwu-unified",
            "enabled_services": _enabled,
            "enabled_service_ids": enabled_ids,
            "owners": registry.list_owners(),
            "tools": tools,
        }

    @unified.tool()
    def zaiwu_catalog() -> dict[str, Any]:
        """Return the service catalog that drives MCP service aggregation."""
        enabled_set = set(enabled_ids)
        items = []
        for descriptor in registry.list_services(domain=DEFAULT_SERVICE_DOMAIN):
            payload = descriptor.to_dict()
            payload["enabled"] = descriptor.service_id in enabled_set
            if descriptor.service_id in enabled_set:
                payload["allocated_port"] = service_ports[descriptor.service_id]
            items.append(payload)
        return {"items": items}

    logger.info(
        "Unified server ready. Services: %s  Total tools: %d",
        enabled_ids,
        len(getattr(getattr(unified, "_tool_manager", None), "_tools", {})),
    )
    return unified


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config", default=None)
    _pre_args, _ = _pre.parse_known_args()
    from zaiwu.services.common.config import load_service_config
    _cfg = load_service_config(_pre_args.config, "unified")

    parser = argparse.ArgumentParser(
        description=(
            "Unified Zaiwu MCP server. Reads config, starts sub-services as background "
            "processes, and proxies all MCP tool calls."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Sub-services started automatically when their required config key is present.\n"
            "Both [service] and [services.service] tables are accepted.\n"
            "  depth_anything3        always started\n"
            "  streamsplat            [services.streamsplat].checkpoint_path\n"
            "  sam3d                  [services.sam3d].workspace_dir\n"
            "  sam3                   [services.sam3].model_path\n"
            "  grounding_dino         [services.grounding_dino].model_name\n"
            "  sam2                   [services.sam2].checkpoint\n"
            "  grounding_dino_sam2    [services.grounding_dino_sam2].enabled (requires grounding_dino + sam2)\n"
            "  seg2track_sam2         [services.seg2track_sam2].enabled (requires grounding_dino)\n"
            "  mv_sam3d               [services.mv_sam3d].mv_sam3d_repo\n"
            "  wildgs_slam            [services.wildgs_slam].droid_pretrained\n"
            "  mesh4d                 [services.mesh4d].ckpt_path\n"
            "  gotrack                [services.gotrack].enabled\n"
            "\n"
            "Example config (~/.zaiwu/config.toml):\n"
            "  [services.streamsplat]\n"
            "  checkpoint_path = '/data/streamsplat.safetensors'\n"
            "  [services.sam3]\n"
            "  model_path = '~/.zaiwu/models/sam3.pt'\n"
        ),
    )
    parser.add_argument(
        "--config", default=None, metavar="FILE",
        help="TOML config file path (default: ~/.zaiwu/config.toml).",
    )
    parser.add_argument(
        "--port", type=int, default=None,
        help="Port for SSE transport. If omitted, stdio transport is used.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--base-service-port", type=int, default=19001, metavar="PORT",
        help="Starting port for internal sub-service allocation (default: 19001).",
    )
    parser.add_argument(
        "--storage-dir",
        type=str,
        default="/tmp/zaiwu/files",
        help="Root directory for file service storage (default: /tmp/zaiwu/files).",
    )
    parser.add_argument(
        "--max-upload-mb",
        type=int,
        default=500,
        help="Maximum file upload size in MB (default: 500).",
    )
    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp_server = create_mcp_server(
        config_path=args.config or "~/.zaiwu/config.toml",
        port=args.port,
        host=args.host,
        base_service_port=args.base_service_port,
        storage_dir=args.storage_dir,
        max_upload_mb=args.max_upload_mb,
    )
    if args.port is not None:
        mcp_server.run(transport="sse")
    else:
        mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
