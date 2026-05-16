"""
VGGT MCP Server.

Loads the VGGT model directly and exposes reconstruction tools via MCP.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)


def create_mcp_server(
    model_name: str = "facebook/VGGT-1B",
    device: str = "auto",
    output_dir: str = "/tmp/zaiwu/runs/vggt",
    port: int | None = None,
    host: str = "127.0.0.1",
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
):
    from mcp.server.fastmcp import FastMCP
    from .core import VGGTReconstructor, discover_image_paths, load_masks_from_dir, to_jsonable

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info("Loading VGGT model: %s on device: %s", model_name, device)
    reconstructor = VGGTReconstructor(model_name=model_name, device=device)
    logger.info("VGGT model loaded successfully")
    queue_runtime: QueuedServiceRuntime | None = None

    kwargs = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("vggt", **kwargs)

    @mcp.tool()
    def vggt_info() -> dict[str, Any]:
        """Return model info and configuration."""
        payload = reconstructor.info()
        payload["output_dir"] = str(out_path)
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    @mcp.tool()
    def reconstruct_scene_from_dir(
        capture_dir: str,
        scene_id: str | None = None,
    ) -> dict[str, Any]:
        """Reconstruct a 3D scene from a directory of images."""
        image_paths = discover_image_paths(capture_dir)
        sid = scene_id or Path(capture_dir).resolve().name
        scene_output_dir = out_path / sid
        scene_output_dir.mkdir(parents=True, exist_ok=True)
        result = reconstructor.reconstruct_scene(image_paths=image_paths, output_dir=scene_output_dir)
        return to_jsonable(result)

    @mcp.tool()
    def reconstruct_objects_from_dir(
        capture_dir: str,
        masks_dir: str,
        scene_id: str | None = None,
    ) -> dict[str, Any]:
        """Reconstruct 3D objects using images and per-object mask directories."""
        image_paths = discover_image_paths(capture_dir)
        masks = load_masks_from_dir(masks_dir, image_paths)
        sid = scene_id or Path(capture_dir).resolve().name
        scene_output_dir = out_path / sid
        scene_output_dir.mkdir(parents=True, exist_ok=True)
        result = reconstructor.reconstruct_objects(
            image_paths=image_paths,
            masks=masks,
            output_dir=scene_output_dir,
        )
        return to_jsonable(result)

    queue_runtime = QueuedServiceRuntime(
        service_id="services.vggt",
        jobs=JobManager(state_dir=job_state_dir),
        operations={
            "reconstruct_scene_from_dir": reconstruct_scene_from_dir,
            "reconstruct_objects_from_dir": reconstruct_objects_from_dir,
        },
        job_poll_interval=job_poll_interval,
        job_lease_seconds=job_lease_seconds,
    )

    return mcp


def parse_args() -> argparse.Namespace:
    # First pass: load TOML config if --config is provided
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config", default=None)
    _pre_args, _ = _pre.parse_known_args()
    from zaiwu.services.common.config import load_service_config
    from zaiwu.platform.model_paths import resolve_model_setting
    _cfg = load_service_config(_pre_args.config, "vggt")

    parser = argparse.ArgumentParser(description="VGGT MCP server.")
    parser.add_argument("--config", default=None, metavar="FILE")
    parser.add_argument("--vggt-model", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="/tmp/zaiwu/runs/vggt")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--storage-dir", type=str, default="/tmp/zaiwu/files")
    parser.add_argument("--max-upload-mb", type=int, default=500)
    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    args.vggt_model = resolve_model_setting("vggt", "vggt_model", args.vggt_model, config_path=args.config)
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp_server = create_mcp_server(
        model_name=args.vggt_model,
        device=args.device,
        output_dir=args.output_dir,
        port=args.port,
        host=args.host,
        job_state_dir=getattr(args, "job_state_dir", "/tmp/zaiwu/jobs"),
        job_poll_interval=float(getattr(args, "job_poll_interval", 1.0)),
        job_lease_seconds=float(getattr(args, "job_lease_seconds", 30.0)),
    )
    if args.port is not None:
        mcp_server.run(transport="sse")
    else:
        mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
