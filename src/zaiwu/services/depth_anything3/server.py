"""
Depth Anything 3 MCP Server.

Uses Depth Anything 3 (DA3) to produce depth maps from a single image or a
directory of images. Output NPY depth files are directly consumable by the
streamsplat MCP server.

Usage:
    python -m zaiwu.services.depth_anything3.server \\
        [--model depth-anything/DA3MONO-LARGE] \\
        [--device cuda]

Prerequisites:
    pip install depth-anything-3
    # Model weights are auto-downloaded from HuggingFace Hub on first use.

Available models (HuggingFace IDs):
    depth-anything/DA3MONO-LARGE    # Relative monocular depth (best for StreamSplat)
    depth-anything/DA3METRIC-LARGE  # Metric depth
    depth-anything/DA3-LARGE-1.1    # Multi-view relative depth
    depth-anything/DA3NESTED-GIANT-LARGE-1.1  # Best quality, needs more VRAM
"""
from __future__ import annotations

import argparse
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from zaiwu.platform.models import ExecutionContext, JobRecord, JobSpec
from zaiwu.platform.jobs.manager import JobManager

logger = logging.getLogger(__name__)

VIDEO_HANDLER = "services.depth_anything3.estimate_from_video"
DIR_HANDLER = "services.depth_anything3.estimate_from_dir"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_frames_from_video(
    video_path: str,
    sample_every_n: int,
) -> list[np.ndarray]:
    """Extract every sample_every_n-th frame from a video as RGB numpy arrays."""
    import cv2

    cap = cv2.VideoCapture(str(Path(video_path).expanduser()))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    frames: list[np.ndarray] = []
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % sample_every_n == 0:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    if not frames:
        raise ValueError(f"No frames extracted from {video_path}")
    return frames


def _collect_image_files(frames_dir: str) -> list[Path]:
    """Return sorted list of image paths from a directory."""
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    p = Path(frames_dir).expanduser()
    files = sorted([f for f in p.iterdir() if f.suffix.lower() in exts])
    if not files:
        raise ValueError(f"No image files found in {frames_dir}")
    return files


def _run_inference(
    images: list[Any],  # list of np.ndarray (RGB) or str paths
    model: Any,
    chunk_size: int,
    process_res: int,
) -> np.ndarray:
    """Run DA3 on a list of images; return stacked [N, H, W] float32 depth array."""
    chunks: list[np.ndarray] = []
    for chunk_start in range(0, len(images), chunk_size):
        chunk = images[chunk_start : chunk_start + chunk_size]
        logger.info(
            "DA3 inference on frames %d-%d of %d",
            chunk_start,
            chunk_start + len(chunk) - 1,
            len(images),
        )
        prediction = model.inference(chunk, process_res=process_res)
        chunks.append(prediction.depth)  # [chunk_n, H, W]
    return np.concatenate(chunks, axis=0)  # [N, H, W] float32


class DepthServiceRuntime:
    """Shared runtime for sync MCP tools and queued background processing."""

    def __init__(
        self,
        *,
        model_name: str,
        device: str,
        chunk_size: int,
        process_res: int,
        file_svc: Any,
        jobs: JobManager,
        warm_model: bool,
        job_poll_interval: float,
        job_lease_seconds: float,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.chunk_size = chunk_size
        self.process_res = process_res
        self.file_svc = file_svc
        self.jobs = jobs
        self.warm_model = warm_model
        self.job_poll_interval = job_poll_interval
        self.job_lease_seconds = job_lease_seconds
        self.job_heartbeat_seconds = max(1.0, min(5.0, job_lease_seconds / 3.0))
        self.worker_id = f"services.depth_anything3:{os.getpid()}"
        self.state_lock = threading.RLock()
        self._state: dict[str, Any] = {"model": None}
        self._worker_thread: threading.Thread | None = None
        self._worker_stop = threading.Event()
        self._start_background_worker()
        if self.warm_model:
            self._start_background_warmup()

    def _start_background_warmup(self) -> None:
        def _warm() -> None:
            try:
                logger.info("Pre-warming DA3 model %s on %s...", self.model_name, self.device)
                with self.state_lock:
                    self._ensure_model()
                logger.info("DA3 model warm-up complete.")
            except Exception:
                logger.exception("DA3 warm-up failed; first job may still be cold.")

        threading.Thread(target=_warm, daemon=True, name="da3-warmup").start()

    def _start_background_worker(self) -> None:
        if self._worker_thread is not None:
            return
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="depth-estimation-worker",
        )
        self._worker_thread.start()

    def _ensure_model(self) -> Any:
        if self._state["model"] is not None:
            return self._state["model"]
        from depth_anything_3.api import DepthAnything3

        logger.info("Loading DA3 model %s (weights auto-downloaded from HuggingFace)...", self.model_name)
        model = DepthAnything3.from_pretrained(self.model_name)
        model.eval()
        model.to(self.device)
        self._state["model"] = model
        logger.info("DA3 model ready on %s.", self.device)
        return model

    def _save_to_file_service(self, depth_3d: np.ndarray) -> str:
        with tempfile.NamedTemporaryFile(suffix="_depth.npy", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        np.save(str(tmp_path), depth_3d)
        output_file_id = self.file_svc.save_output(tmp_path)
        tmp_path.unlink(missing_ok=True)
        return output_file_id

    def estimate_from_video_sync(
        self,
        video_file_id: str,
        *,
        sample_every_n: int = 1,
    ) -> dict[str, Any]:
        with self.state_lock:
            video_path = self.file_svc.resolve(video_file_id)
            logger.info(
                "Extracting frames from %s (sample_every_n=%d)...",
                video_path,
                sample_every_n,
            )
            frames = _extract_frames_from_video(str(video_path), sample_every_n)
            logger.info("Extracted %d frames; running DA3 depth estimation...", len(frames))
            depth_3d = _run_inference(frames, self._ensure_model(), self.chunk_size, self.process_res)
            output_file_id = self._save_to_file_service(depth_3d)
            logger.info("Depth saved as %s shape=%s", output_file_id, depth_3d.shape)
        return {
            "output_file_id": output_file_id,
            "shape": list(depth_3d.shape),
            "dtype": "float32",
        }

    def estimate_from_dir_sync(self, frames_dir: str) -> dict[str, Any]:
        with self.state_lock:
            image_files = _collect_image_files(frames_dir)
            logger.info(
                "Running DA3 depth estimation on %d images from %s...",
                len(image_files),
                frames_dir,
            )
            depth_3d = _run_inference(
                [str(f) for f in image_files],
                self._ensure_model(),
                self.chunk_size,
                self.process_res,
            )
            output_file_id = self._save_to_file_service(depth_3d)
            logger.info("Depth saved as %s shape=%s", output_file_id, depth_3d.shape)
        return {
            "output_file_id": output_file_id,
            "shape": list(depth_3d.shape),
            "dtype": "float32",
        }

    def enqueue_video_job(
        self,
        video_file_id: str,
        *,
        sample_every_n: int = 1,
        requested_by: str = "mcp",
    ) -> JobRecord:
        return self.jobs.submit(
            JobSpec(
                handler=VIDEO_HANDLER,
                payload={"video_file_id": video_file_id, "sample_every_n": sample_every_n},
                requested_by=requested_by,
                labels={"service_id": "services.depth_anything3"},
            ),
            execution_context=ExecutionContext(target="local", labels={"service_id": "services.depth_anything3"}),
            enqueue_only=True,
        )

    def enqueue_dir_job(
        self,
        frames_dir: str,
        *,
        requested_by: str = "mcp",
    ) -> JobRecord:
        return self.jobs.submit(
            JobSpec(
                handler=DIR_HANDLER,
                payload={"frames_dir": frames_dir},
                requested_by=requested_by,
                labels={"service_id": "services.depth_anything3"},
            ),
            execution_context=ExecutionContext(target="local", labels={"service_id": "services.depth_anything3"}),
            enqueue_only=True,
        )

    def get_job_status(self, job_id: str) -> dict[str, Any]:
        record = self.jobs.get_job(job_id)
        if record is None:
            raise ValueError(f"Unknown job: {job_id}")
        return record.to_dict()

    def worker_status(self) -> dict[str, Any]:
        queue_counts = {"queued": 0, "running": 0, "cancel_requested": 0}
        for record in self.jobs.list_jobs():
            if record.spec.handler not in {VIDEO_HANDLER, DIR_HANDLER}:
                continue
            if record.status in queue_counts:
                queue_counts[record.status] += 1
        return {
            "worker_id": self.worker_id,
            "worker_active": bool(self._worker_thread and self._worker_thread.is_alive()),
            "model_loaded": self._state["model"] is not None,
            "warm_model": self.warm_model,
            "job_poll_interval": self.job_poll_interval,
            "job_lease_seconds": self.job_lease_seconds,
            "queue": queue_counts,
            "job_handlers": [VIDEO_HANDLER, DIR_HANDLER],
        }

    def _worker_loop(self) -> None:
        logger.info(
            "Depth worker started (poll_interval=%.2fs lease=%.1fs).",
            self.job_poll_interval,
            self.job_lease_seconds,
        )
        handlers = [VIDEO_HANDLER, DIR_HANDLER]
        execution_context = ExecutionContext(target="local", labels={"service_id": "services.depth_anything3"})
        while not self._worker_stop.is_set():
            record = self.jobs.claim_next(
                handlers,
                worker_id=self.worker_id,
                execution_context=execution_context,
                lease_seconds=self.job_lease_seconds,
            )
            if record is None:
                self._worker_stop.wait(self.job_poll_interval)
                continue
            self._run_claimed_job(record)

    def _run_claimed_job(self, record: JobRecord) -> None:
        stop_heartbeat = threading.Event()

        def _heartbeat() -> None:
            while not stop_heartbeat.wait(self.job_heartbeat_seconds):
                updated = self.jobs.heartbeat(
                    record.spec.job_id,
                    worker_id=self.worker_id,
                    lease_seconds=self.job_lease_seconds,
                )
                if updated is None:
                    return

        heartbeat_thread = threading.Thread(
            target=_heartbeat,
            daemon=True,
            name=f"depth-job-heartbeat-{record.spec.job_id[:8]}",
        )
        heartbeat_thread.start()
        try:
            if record.spec.handler == VIDEO_HANDLER:
                result = self.estimate_from_video_sync(
                    record.spec.payload["video_file_id"],
                    sample_every_n=int(record.spec.payload.get("sample_every_n", 1)),
                )
            elif record.spec.handler == DIR_HANDLER:
                result = self.estimate_from_dir_sync(record.spec.payload["frames_dir"])
            else:
                raise ValueError(f"Unsupported depth job handler: {record.spec.handler}")
            self.jobs.complete_job(record.spec.job_id, result=result, worker_id=self.worker_id)
        except Exception as exc:
            logger.exception("Depth worker failed job %s", record.spec.job_id)
            self.jobs.complete_job(record.spec.job_id, error=str(exc), worker_id=self.worker_id)
        finally:
            stop_heartbeat.set()
            heartbeat_thread.join(timeout=1.0)


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

def create_mcp_server(
    model_name: str = "depth-anything/DA3MONO-LARGE",
    device: str = "cuda",
    chunk_size: int = 16,
    process_res: int = 504,
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 500,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
    warm_model: bool = True,
) -> Any:
    """Build and return a FastMCP server for depth estimation."""
    from mcp.server.fastmcp import FastMCP
    from zaiwu.platform.observability import build_health_report
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes

    file_svc = FileService(storage_dir, max_upload_mb)
    jobs = JobManager(state_dir=job_state_dir)
    runtime = DepthServiceRuntime(
        model_name=model_name,
        device=device,
        chunk_size=chunk_size,
        process_res=process_res,
        file_svc=file_svc,
        jobs=jobs,
        warm_model=warm_model,
        job_poll_interval=job_poll_interval,
        job_lease_seconds=job_lease_seconds,
    )

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("depth-estimation", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    @mcp.tool()
    def depth_info() -> dict[str, Any]:
        """Return configuration and worker status for the DA3 instance."""
        return {
            "backend": "depth-anything-3:direct",
            "model_name": model_name,
            "device": device,
            "chunk_size": chunk_size,
            "process_res": process_res,
            "job_state_dir": job_state_dir,
            **runtime.worker_status(),
        }

    @mcp.tool()
    def estimate_from_video(
        video_file_id: str,
        sample_every_n: int = 1,
    ) -> dict[str, Any]:
        """
        Estimate depth maps from a video file synchronously.

        This is kept for compatibility. Prefer ``estimate_from_video_async`` when
        the caller can tolerate polling for a background result.
        """
        return runtime.estimate_from_video_sync(video_file_id, sample_every_n=sample_every_n)

    @mcp.tool()
    def estimate_from_dir(frames_dir: str) -> dict[str, Any]:
        """
        Estimate depth maps from a directory of images synchronously.

        This is kept for compatibility. Prefer ``estimate_from_dir_async`` for
        queue-backed processing by the long-lived worker.
        """
        return runtime.estimate_from_dir_sync(frames_dir)

    @mcp.tool()
    def estimate_from_video_async(
        video_file_id: str,
        sample_every_n: int = 1,
        requested_by: str = "mcp",
    ) -> dict[str, Any]:
        """Submit a background depth estimation job for a video and return a job id."""
        record = runtime.enqueue_video_job(
            video_file_id,
            sample_every_n=sample_every_n,
            requested_by=requested_by,
        )
        return {
            "job_id": record.spec.job_id,
            "status": record.status,
            "handler": record.spec.handler,
        }

    @mcp.tool()
    def estimate_from_dir_async(
        frames_dir: str,
        requested_by: str = "mcp",
    ) -> dict[str, Any]:
        """Submit a background depth estimation job for a directory of frames."""
        record = runtime.enqueue_dir_job(frames_dir, requested_by=requested_by)
        return {
            "job_id": record.spec.job_id,
            "status": record.status,
            "handler": record.spec.handler,
        }

    @mcp.tool()
    def depth_job_status(job_id: str) -> dict[str, Any]:
        """Return the persisted status for a queued depth estimation job."""
        return runtime.get_job_status(job_id)

    if port is not None:
        from starlette.requests import Request
        from starlette.responses import JSONResponse, Response

        @mcp.custom_route("/readyz", methods=["GET"])
        async def _ready(request: Request) -> Response:
            worker_status = runtime.worker_status()
            checks = [
                {"name": "file_service", "ok": file_svc.storage_dir.exists(), "storage_dir": str(file_svc.storage_dir)},
                {"name": "jobs", "ok": Path(job_state_dir).expanduser().exists(), "job_state_dir": job_state_dir},
                {"name": "worker", "ok": worker_status["worker_active"], "worker_id": worker_status["worker_id"]},
            ]
            return JSONResponse(
                build_health_report(
                    service_id="services.depth_anything3",
                    owner="team-infra",
                    checks=checks,
                    extras=worker_status,
                )
            )

    return mcp


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    # Pre-pass: read --config before building the full parser so that config
    # file values can be applied as defaults (CLI still overrides everything).
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config", default=None)
    _pre_args, _ = _pre.parse_known_args()
    from zaiwu.services.common.config import load_service_config
    from zaiwu.platform.model_paths import resolve_model_setting

    _cfg = load_service_config(_pre_args.config, "depth_anything3")

    parser = argparse.ArgumentParser(description="Depth Anything 3 MCP server.")
    parser.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="TOML config file path (default: ~/.zaiwu/config.toml, section [depth_anything3]).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Depth model path or HuggingFace model ID. If omitted, Zaiwu first checks "
            "<models.root>/depth_anything3/DA3MONO-LARGE and then falls back to "
            "depth-anything/DA3MONO-LARGE."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device: 'cuda', 'cuda:1', 'cpu' (default: cuda).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=16,
        help="Number of frames per inference batch (default: 16). Reduce for lower VRAM.",
    )
    parser.add_argument(
        "--process-res",
        type=int,
        default=504,
        help="Internal processing resolution for DA3 (default: 504).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port for SSE transport. If omitted, stdio transport is used.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host for SSE transport (default: 127.0.0.1).",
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
    parser.add_argument(
        "--job-state-dir",
        type=str,
        default="/tmp/zaiwu/jobs",
        help="Directory containing persisted queued jobs (default: /tmp/zaiwu/jobs).",
    )
    parser.add_argument(
        "--job-poll-interval",
        type=float,
        default=1.0,
        help="Seconds between queue polls when idle (default: 1.0).",
    )
    parser.add_argument(
        "--job-lease-seconds",
        type=float,
        default=30.0,
        help="Lease duration before an abandoned running job can be reclaimed (default: 30).",
    )
    parser.add_argument(
        "--warm-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-warm the DA3 model at startup (default: true).",
    )
    parser.add_argument(
        "--venv",
        type=str,
        default=None,
        help="Path to a virtual environment to use for this service (used by zaiwu-unified).",
    )
    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    args.model = resolve_model_setting("depth_anything3", "model", args.model, config_path=args.config)
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp = create_mcp_server(
        model_name=args.model,
        device=args.device,
        chunk_size=args.chunk_size,
        process_res=args.process_res,
        port=args.port,
        host=args.host,
        storage_dir=args.storage_dir,
        max_upload_mb=args.max_upload_mb,
        job_state_dir=args.job_state_dir,
        job_poll_interval=args.job_poll_interval,
        job_lease_seconds=args.job_lease_seconds,
        warm_model=args.warm_model,
    )
    mcp.run(transport="sse" if args.port is not None else "stdio")


if __name__ == "__main__":
    main()
