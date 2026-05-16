"""
Seg2Track-SAM2 MCP Server — stable object tracking via SAM2 memory bank.

Uses SAM2's video predictor with Seg2Track Addition/Removal/Reprompting
management for fundamentally stable track IDs.  Delegates detection to the
``grounding_dino`` MCP service via MCP tool calls.

Architecture::

    seg2track_sam2 MCP
      ├── SAM2 video predictor (loaded locally)
      ├── MCP call → grounding_dino MCP (detect)
      └── Seg2Track session management (sliding window streaming)

Usage::

    python -m zaiwu.services.seg2track_sam2.server \\
        --gdino-url http://127.0.0.1:19005/sse \\
        [--port 19010]
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
from pathlib import Path
from typing import Any

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MCP client helper — call a tool on a remote MCP service
# ---------------------------------------------------------------------------

async def _async_call(url: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute a single MCP tool via SSE."""
    from mcp.client.session import ClientSession
    from mcp.client.sse import sse_client

    async with sse_client(url, sse_read_timeout=1200) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=args)
            if result.isError:
                err = ""
                if result.content:
                    err = getattr(result.content[0], "text", str(result.content))
                raise RuntimeError(f"MCP tool '{tool_name}' error: {err}")
            text = result.content[0].text if result.content else "{}"
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"result": text}


def _call_mcp(url: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Synchronous wrapper for _async_call."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, _async_call(url, tool_name, args))
            return future.result()
    return asyncio.run(_async_call(url, tool_name, args))


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

def create_mcp_server(
    gdino_url: str = "http://127.0.0.1:19005/sse",
    sam2_model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
    sam2_checkpoint: str = "",
    device: str = "auto",
    detect_interval: int = 5,
    window_size: int = 300,
    removal_patience: int = 15,
    reprompt_threshold: float = 0.5,
    box_threshold: float = 0.3,
    text_threshold: float = 0.25,
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 500,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
) -> Any:
    from mcp.server.fastmcp import FastMCP
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes
    from zaiwu.services.seg2track_sam2.tracker import Seg2TrackRunner

    runner = Seg2TrackRunner(
        sam2_model_cfg=sam2_model_cfg,
        sam2_checkpoint=sam2_checkpoint,
        device=device,
        detect_interval=detect_interval,
        window_size=window_size,
        removal_patience=removal_patience,
        reprompt_threshold=reprompt_threshold,
    )

    file_svc = FileService(storage_dir, max_upload_mb)
    queue_runtime: QueuedServiceRuntime | None = None

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("seg2track-sam2", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    # Grounding DINO detection via MCP
    _gdino_url = gdino_url
    _box_threshold = box_threshold
    _text_threshold = text_threshold

    def _gdino_detect(image_b64: str, text_prompt: str, box_th: float, txt_th: float) -> list[dict]:
        res = _call_mcp(_gdino_url, "detect", {
            "image_base64": image_b64,
            "text_prompt": text_prompt,
            "box_threshold": box_th,
            "text_threshold": txt_th,
        })
        return res.get("detections", [])

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @mcp.tool()
    def seg2track_info() -> dict[str, Any]:
        """Return Seg2Track-SAM2 configuration info."""
        payload = {
            "gdino_url": _gdino_url,
            "sam2_model_cfg": sam2_model_cfg,
            "device": runner.device,
            "detect_interval": detect_interval,
            "window_size": window_size,
            "removal_patience": removal_patience,
            "reprompt_threshold": reprompt_threshold,
            "box_threshold": _box_threshold,
            "text_threshold": _text_threshold,
        }
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    @mcp.tool()
    def seg2track_init(
        text_prompt: str = "object.",
        detect_interval: int = 5,
        window_size: int = 300,
        removal_patience: int = 15,
        reprompt_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Create a new Seg2Track tracking session.

        Call ``seg2track_add_frame`` to process frames one-by-one through
        the session.  The session maintains stable ``s2t_*`` track IDs
        across frames using SAM2's memory bank.

        Args:
            text_prompt: Initial Grounding DINO prompt (dot-separated labels).
            detect_interval: Run Grounding DINO every N frames.
            window_size: Max frames per SAM2 sliding window.
            removal_patience: Remove tracks after this many consecutive low-IoU frames.
            reprompt_threshold: IoU threshold below which tracks are reprompted.

        Returns:
            ``{session_id: str}``.
        """
        session_id = runner.create_session(
            detect_interval=detect_interval,
            window_size=window_size,
            removal_patience=removal_patience,
            reprompt_threshold=reprompt_threshold,
        )
        return {"session_id": session_id}

    @mcp.tool()
    def seg2track_add_frame(
        session_id: str,
        frame_idx: int,
        timestamp: float,
        image_base64: str,
        text_prompt: str = "object.",
    ) -> dict[str, Any]:
        """Process one frame through a Seg2Track session.

        Writes the frame into the current sliding window, runs SAM2
        propagation, and (every ``detect_interval`` frames) runs Grounding
        DINO detection with Addition/Removal/Reprompting management.

        The ``text_prompt`` is used on the next detection pass, so VLM-
        discovered object categories take effect immediately.

        Args:
            session_id: Session from ``seg2track_init``.
            frame_idx: Global frame index (1-based).
            timestamp: Frame timestamp in seconds.
            image_base64: Base-64 JPEG/PNG image.
            text_prompt: Dot-separated labels for Grounding DINO.

        Returns:
            FrameBatch dict with stable ``s2t_*`` track_ids.
        """
        session = runner.get_session(session_id)
        image_bytes = base64.b64decode(image_base64)

        result = session.add_frame(
            frame_idx=frame_idx,
            image_bytes=image_bytes,
            text_prompt=text_prompt,
            detect_fn=_gdino_detect,
            box_threshold=_box_threshold,
            text_threshold=_text_threshold,
        )
        result["timestamp"] = timestamp
        return result

    @mcp.tool()
    def seg2track_parse_video(
        video_file_id: str,
        text_prompt: str = "object.",
        detect_interval: int = 5,
        window_size: int = 300,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Run Seg2Track on a full video (batch mode).

        Upload the video via the file service first, then pass the file_id.
        Processes every frame through the Seg2Track pipeline.

        Args:
            video_file_id: file_id of the uploaded video.
            text_prompt: Dot-separated labels for Grounding DINO.
            detect_interval: Run Grounding DINO every N frames.
            window_size: Max frames per SAM2 sliding window.
            box_threshold: Grounding DINO box confidence threshold.
            text_threshold: Grounding DINO text confidence threshold.

        Returns:
            ``{frame_count: int, frames: [FrameBatch, ...]}``.
        """
        import cv2

        video_path = str(file_svc.resolve(video_file_id))
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps < 1e-6:
            fps = 30.0

        session_id = runner.create_session(
            detect_interval=detect_interval,
            window_size=window_size,
        )
        session = runner.get_session(session_id)

        frames: list[dict[str, Any]] = []
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                idx += 1
                timestamp = float((idx - 1) / fps)

                _, buf = cv2.imencode(".jpg", frame)
                image_bytes = buf.tobytes()

                result = session.add_frame(
                    frame_idx=idx,
                    image_bytes=image_bytes,
                    text_prompt=text_prompt,
                    detect_fn=_gdino_detect,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold,
                )
                result["timestamp"] = timestamp
                frames.append(result)
        finally:
            cap.release()
            runner.close_session(session_id)

        return {
            "video_file_id": video_file_id,
            "frame_count": len(frames),
            "frames": frames,
        }

    @mcp.tool()
    def seg2track_close(session_id: str) -> dict[str, Any]:
        """Close and clean up a Seg2Track tracking session.

        Args:
            session_id: Session from ``seg2track_init``.
        """
        runner.close_session(session_id)
        return {"ok": True}

    queue_runtime = QueuedServiceRuntime(
        service_id="services.seg2track_sam2",
        jobs=JobManager(state_dir=job_state_dir),
        operations={"seg2track_parse_video": seg2track_parse_video},
        job_poll_interval=job_poll_interval,
        job_lease_seconds=job_lease_seconds,
    )

    return mcp


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config", default=None)
    _pre_args, _ = _pre.parse_known_args()
    from zaiwu.services.common.config import load_service_config
    _cfg = load_service_config(_pre_args.config, "seg2track_sam2")

    parser = argparse.ArgumentParser(
        description="Seg2Track-SAM2 MCP server (stable tracking via SAM2 memory bank).",
    )
    parser.add_argument("--config", default=None, metavar="FILE")
    parser.add_argument("--gdino-url", type=str, default="http://127.0.0.1:19005/sse",
                        help="SSE URL of the grounding_dino MCP service.")
    parser.add_argument("--sam2-model-cfg", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--sam2-checkpoint", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--detect-interval", type=int, default=5)
    parser.add_argument("--window-size", type=int, default=300)
    parser.add_argument("--removal-patience", type=int, default=15)
    parser.add_argument("--reprompt-threshold", type=float, default=0.5)
    parser.add_argument("--box-threshold", type=float, default=0.3)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--storage-dir", type=str, default="/tmp/zaiwu/files")
    parser.add_argument("--max-upload-mb", type=int, default=500)
    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp_server = create_mcp_server(
        gdino_url=args.gdino_url,
        sam2_model_cfg=args.sam2_model_cfg,
        sam2_checkpoint=args.sam2_checkpoint,
        device=args.device,
        detect_interval=args.detect_interval,
        window_size=args.window_size,
        removal_patience=args.removal_patience,
        reprompt_threshold=args.reprompt_threshold,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        port=args.port,
        host=args.host,
        storage_dir=args.storage_dir,
        max_upload_mb=args.max_upload_mb,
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
