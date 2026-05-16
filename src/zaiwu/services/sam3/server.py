"""
SAM3 MCP Server.

Uses Ultralytics (YOLO/SAM) directly (no Docker) to detect and track
objects in video frames.

Usage:
    python -m zaiwu.services.sam3.server \\
        --model-path ~/.zaiwu/models/sam3.pt \\
        [--device auto] \\
        [--confidence 0.25] \\
        [--frame-dump-dir /tmp/frames]
"""
from __future__ import annotations

import argparse
import base64
import logging
import tempfile
from pathlib import Path
from typing import Any

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BODY_TERMS = frozenset({
    "person", "human", "body", "hand", "arm", "leg",
    "face", "head", "torso", "man", "woman", "boy", "girl",
})


def _segment_kind(label: str) -> str:
    return "body" if any(t in label for t in _BODY_TERMS) else "object"


def _prompt_match(label: str, prompts: list[str]) -> bool:
    return any(p in label or label in p for p in prompts)


def _select_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            dev = f"cuda:{torch.cuda.current_device()}"
            logger.info("Using CUDA: %s (%s)", dev, torch.cuda.get_device_name(0))
            return dev
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            logger.info("Using MPS (Apple Silicon)")
            return "mps"
    except Exception:
        pass
    logger.warning("Falling back to CPU.")
    return "cpu"


# ---------------------------------------------------------------------------
# Ultralytics runner
# ---------------------------------------------------------------------------

class UltralyticsRunner:
    """Load a YOLO/SAM model and run per-frame detection + tracking."""

    def __init__(
        self,
        weights_path: str,
        confidence: float = 0.25,
        device: str = "auto",
        frame_dump_dir: str | None = None,
    ) -> None:
        self._weights_path = weights_path.strip()
        self._conf = confidence
        self._frame_dump_dir = frame_dump_dir
        self._device = _select_device() if device == "auto" else device
        self._model = self._load_model()

    @property
    def device(self) -> str:
        return self._device

    def _load_model(self):
        try:
            from ultralytics import YOLO  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "sam3 requires ultralytics. Install: pip install ultralytics"
            ) from exc
        weights = Path(self._weights_path)
        if not weights.exists():
            raise RuntimeError(f"YOLO weights not found: {weights}")
        fname = weights.name.lower()
        if "sam" in fname:
            from ultralytics import SAM
            return SAM(str(weights))
        from ultralytics import YOLO
        return YOLO(str(weights))

    def process_frame(
        self,
        frame_idx: int,
        timestamp: float,
        prompts: list[str],
        image_b64: str | None,
    ) -> dict[str, Any]:
        empty: dict[str, Any] = {
            "frame_idx": frame_idx, "timestamp": timestamp,
            "image_b64": image_b64, "instances": [],
        }
        image_data = (image_b64 or "").strip()
        if not image_data:
            return empty
        frame = self._decode_b64(image_data)
        if frame is None:
            return empty
        self._dump_frame(frame_idx, frame)

        stride = 32
        if hasattr(self._model, "stride"):
            stride = int(self._model.stride)
        elif hasattr(self._model, "model") and hasattr(self._model.model, "stride"):
            try:
                stride = int(self._model.model.stride.max())
            except Exception:
                pass
        base = 1024
        imgsz = base if base % stride == 0 else ((base // stride) + 1) * stride

        results = self._model.track(
            frame, persist=True, verbose=False, conf=self._conf,
            tracker="bytetrack.yaml", device=self._device, imgsz=imgsz,
        )
        if not results:
            return {**empty, "image_b64": image_b64}
        return self._frame_batch_from_result(
            result=results[0],
            frame_idx=frame_idx,
            timestamp=timestamp,
            prompts=prompts,
            image_b64=image_b64,
        )

    def process_video(
        self,
        video_path: str,
        prompts: list[str],
        start_frame: int,
        max_frames: int | None,
    ) -> list[dict[str, Any]]:
        try:
            import cv2
        except Exception as exc:
            raise RuntimeError(
                "sam3 parse_video requires opencv. Install: pip install opencv-python-headless"
            ) from exc

        p = Path(video_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Video not found: {p}")

        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {p}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()
        if fps <= 1e-6:
            fps = 30.0

        start = max(1, int(start_frame))
        parsed = 0
        frames: list[dict[str, Any]] = []
        imgsz = 1024
        frame_no = 0
        result_stream = self._model.track(
            source=str(p),
            stream=True,
            persist=True,
            verbose=False,
            conf=self._conf,
            tracker="bytetrack.yaml",
            device=self._device,
            imgsz=imgsz,
        )
        for result in result_stream:
            frame_no += 1
            if frame_no < start:
                continue
            if max_frames is not None and parsed >= int(max_frames):
                break
            timestamp = float((frame_no - 1) / fps)
            frames.append(
                self._frame_batch_from_result(
                    result=result,
                    frame_idx=frame_no,
                    timestamp=timestamp,
                    prompts=prompts,
                    image_b64=None,
                )
            )
            parsed += 1
        return frames

    def _frame_batch_from_result(
        self,
        result: Any,
        frame_idx: int,
        timestamp: float,
        prompts: list[str],
        image_b64: str | None,
    ) -> dict[str, Any]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return {
                "frame_idx": frame_idx,
                "timestamp": timestamp,
                "image_b64": image_b64,
                "instances": [],
            }

        names = getattr(result, "names", {})
        xyxy_list = boxes.xyxy.tolist() if boxes.xyxy is not None else []
        conf_list = boxes.conf.tolist() if boxes.conf is not None else []
        cls_list = boxes.cls.tolist() if boxes.cls is not None else []
        id_list = boxes.id.tolist() if boxes.id is not None else []

        normalised = [p.strip().lower() for p in prompts if p.strip()]
        raw_instances: list[dict[str, Any]] = []
        instances: list[dict[str, Any]] = []
        for idx, bbox in enumerate(xyxy_list):
            cls_idx = int(cls_list[idx]) if idx < len(cls_list) else -1
            label = str(names.get(cls_idx, f"cls_{cls_idx}")).lower()
            conf = float(conf_list[idx]) if idx < len(conf_list) else 0.0
            track_id = (
                f"trk_{int(id_list[idx])}" if idx < len(id_list) else f"trk_f{frame_idx}_{idx}"
            )
            item = {
                "mask_ref": f"mask://frame_{frame_idx:05d}/{track_id}",
                "bbox": [float(v) for v in bbox],
                "track_id": track_id,
                "concept_label": label,
                "segment_kind": _segment_kind(label),
                "score": conf,
            }
            raw_instances.append(item)
            if normalised and not _prompt_match(label, normalised):
                continue
            instances.append(item)

        if normalised and not instances and raw_instances:
            logger.warning(
                "Prompt filtering removed all detections on frame %s; returning unfiltered detections.",
                frame_idx,
            )
            instances = raw_instances

        return {
            "frame_idx": frame_idx,
            "timestamp": timestamp,
            "image_b64": image_b64,
            "instances": instances,
        }

    def _decode_b64(self, b64_str: str):
        try:
            import cv2
            import numpy as np
        except Exception as exc:
            raise RuntimeError(
                "sam3 requires opencv. Install: pip install opencv-python-headless"
            ) from exc
        try:
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            raw = base64.b64decode(b64_str)
            arr = np.frombuffer(raw, dtype=np.uint8)
            return cv2.imdecode(arr, flags=1)
        except Exception:
            return None

    def _dump_frame(self, frame_idx: int, frame) -> None:
        try:
            import cv2
        except Exception:
            return
        out_dir = (
            Path(self._frame_dump_dir)
            if self._frame_dump_dir
            else Path(tempfile.gettempdir()) / "sam3_frames"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{frame_idx:06d}.jpg"), frame)


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

def create_mcp_server(
    model_path: str,
    device: str = "auto",
    confidence: float = 0.25,
    frame_dump_dir: str | None = None,
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 500,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
):
    """Build and return a FastMCP server for video parsing."""
    from mcp.server.fastmcp import FastMCP
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes

    logger.info(
        "Loading video parsing model: %s  device=%s  confidence=%.2f",
        model_path, device, confidence,
    )
    runner = UltralyticsRunner(
        weights_path=model_path,
        confidence=confidence,
        device=device,
        frame_dump_dir=frame_dump_dir,
    )
    logger.info("Model ready on device: %s", runner.device)

    file_svc = FileService(storage_dir, max_upload_mb)
    queue_runtime: QueuedServiceRuntime | None = None

    kwargs = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("video-parsing", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    # ------------------------------------------------------------------
    @mcp.tool()
    def perception_info() -> dict[str, Any]:
        """
        Return current status of the perception pipeline.

        Returns:
            backend (str): "ultralytics:direct".
            model_path (str): path to the loaded weights file.
            device (str): torch device in use.
        """
        payload = {
            "backend": "ultralytics:direct",
            "model_path": model_path,
            "device": runner.device,
        }
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    # ------------------------------------------------------------------
    @mcp.tool()
    def parse_frame(
        frame_idx: int,
        timestamp: float,
        image_base64: str,
        prompts: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Detect and track objects in a single video frame.

        Args:
            frame_idx:      Zero-based frame index in the video sequence.
            timestamp:      Frame timestamp in seconds.
            image_base64:   Base-64-encoded JPEG or PNG frame image.
            prompts:        Optional list of concept labels to filter results
                            (e.g. ["person", "chair"]). Empty = return all.

        Returns:
            FrameBatch dict::

              {
                "frame_idx": int,
                "timestamp": float,
                "image_b64": str | null,
                "instances": [
                  {
                    "mask_ref":      str,           # e.g. "mask://frame_00001/trk_3"
                    "bbox":          [x1, y1, x2, y2],
                    "track_id":      str,           # e.g. "trk_3"
                    "concept_label": str,           # lowercased class name
                    "segment_kind":  "body" | "object",
                    "score":         float          # detection confidence
                  },
                  ...
                ]
              }
        """
        return runner.process_frame(
            frame_idx=frame_idx,
            timestamp=timestamp,
            prompts=prompts or [],
            image_b64=image_base64,
        )

    # ------------------------------------------------------------------
    @mcp.tool()
    def parse_video(
        video_file_id: str,
        prompts: list[str] | None = None,
        max_frames: int | None = None,
        start_frame: int = 1,
    ) -> dict[str, Any]:
        """
        Detect and track objects across a full video in one MCP call.

        Upload the video via the file service first (see ``file_info`` for the
        upload URL), then pass the returned ``file_id`` here.

        Args:
            video_file_id: file_id of the input video file (from file upload).
            prompts: Optional concept filters (e.g. ["person", "chair"]).
            max_frames: Optional maximum number of frames to parse.
            start_frame: 1-based start frame index.

        Returns:
            {
              "video_file_id": str,
              "frame_count": int,
              "frames": [FrameBatch, ...]
            }
        """
        video_path = str(file_svc.resolve(video_file_id))
        frames = runner.process_video(
            video_path=video_path,
            prompts=prompts or [],
            start_frame=start_frame,
            max_frames=max_frames,
        )
        return {
            "video_file_id": video_file_id,
            "frame_count": len(frames),
            "frames": frames,
        }

    queue_runtime = QueuedServiceRuntime(
        service_id="services.sam3",
        jobs=JobManager(state_dir=job_state_dir),
        operations={
            "parse_frame": parse_frame,
            "parse_video": parse_video,
        },
        job_poll_interval=job_poll_interval,
        job_lease_seconds=job_lease_seconds,
    )

    return mcp


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config", default=None)
    _pre_args, _ = _pre.parse_known_args()
    from zaiwu.services.common.config import load_service_config
    from zaiwu.platform.model_paths import resolve_path_setting
    _cfg = load_service_config(_pre_args.config, "sam3")

    parser = argparse.ArgumentParser(
        description="SAM3 MCP server."
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="TOML config file path (default: ~/.zaiwu/config.toml, section [sam3]).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to the YOLO/SAM weights file (e.g. ~/.zaiwu/models/sam3.pt).",
    )
    parser.add_argument(
        "--workspace-dir",
        type=str,
        default=None,
        help="Fallback workspace dir. Will look for sam3.pt here if --model-path not provided.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device: 'auto', 'cuda', 'cuda:1', 'mps', 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Detection confidence threshold (default: 0.25).",
    )
    parser.add_argument(
        "--frame-dump-dir",
        type=str,
        default=None,
        help="Optional directory to dump decoded frames as JPEG files for debugging.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to run the SSE server on. If not provided, stdio transport is used.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to run the SSE server on (default: 127.0.0.1).",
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
        "--venv",
        type=str,
        default=None,
        help="Path to a virtual environment to use for this service (used by zaiwu-unified).",
    )
    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    args.workspace_dir = resolve_path_setting(
        "sam3",
        "workspace_dir",
        args.workspace_dir,
        config_path=args.config,
    )

    if not args.model_path:
        args.model_path = resolve_path_setting(
            "sam3",
            "model_path",
            args.model_path,
            config_path=args.config,
        )

    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp_server = create_mcp_server(
        model_path=args.model_path,
        device=args.device,
        confidence=args.confidence,
        frame_dump_dir=args.frame_dump_dir,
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
