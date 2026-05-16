"""
SAM 2 MCP Server — image segmentation + video mask propagation.

Uses ``facebook/sam2.1-hiera-large`` for prompted segmentation (box/point)
and temporal mask propagation across video frames.

Usage::

    python -m zaiwu.services.sam2.server \\
        --model-cfg configs/sam2.1/sam2.1_hiera_l.yaml \\
        --checkpoint /path/to/sam2.1_hiera_large.pt \\
        [--device auto] [--port 19008]
"""
from __future__ import annotations

import argparse
import base64
import logging
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)


def _select_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"cuda:{torch.cuda.current_device()}"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


# ---------------------------------------------------------------------------
# SAM2Runner
# ---------------------------------------------------------------------------

class SAM2Runner:
    """Stateful SAM 2 runner with image predictor and video predictor."""

    def __init__(
        self,
        model_cfg: str,
        checkpoint: str,
        device: str = "auto",
    ) -> None:
        self._model_cfg = model_cfg
        self._checkpoint = checkpoint
        self._device = _select_device() if device == "auto" else device
        self._image_predictor = None
        self._video_predictor = None
        self._lock = threading.RLock()
        # session_id → {inference_state, frames_dir, frame_paths}
        self._sessions: dict[str, dict[str, Any]] = {}

    @property
    def device(self) -> str:
        return self._device

    def _ensure_models(self) -> None:
        if self._image_predictor is not None:
            return
        import torch
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        logger.info("Loading SAM 2: cfg=%s ckpt=%s device=%s", self._model_cfg, self._checkpoint, self._device)
        sam2_model = build_sam2(self._model_cfg, self._checkpoint, device=self._device)
        self._image_predictor = SAM2ImagePredictor(sam2_model)
        self._video_predictor = build_sam2_video_predictor(self._model_cfg, self._checkpoint, device=self._device)
        logger.info("SAM 2 ready on %s", self._device)

    def segment_image(
        self,
        image: np.ndarray,
        boxes: list[list[float]],
        labels: list[str],
    ) -> list[dict[str, Any]]:
        """Segment objects in a single image given bounding boxes.

        Returns list of ``{mask_rle, label, score}``.
        """
        import torch
        from zaiwu.services.common.rle import mask_to_rle

        with self._lock:
            self._ensure_models()
            self._image_predictor.set_image(image)

            if not boxes:
                return []

            input_boxes = np.array(boxes, dtype=np.float32)
            masks, scores, _ = self._image_predictor.predict(
                box=input_boxes,
                multimask_output=False,
            )

        # masks shape: [N, 1, H, W] or [N, H, W]
        if masks.ndim == 4:
            masks = masks[:, 0]
        results: list[dict[str, Any]] = []
        for i in range(len(masks)):
            binary = (masks[i] > 0).astype(np.uint8)
            results.append({
                "mask_rle": mask_to_rle(binary),
                "label": labels[i] if i < len(labels) else "object",
                "score": float(scores[i]) if i < len(scores) else 0.0,
            })
        return results

    def init_video(self, frames_dir: str) -> str:
        """Initialise a video tracking session from a directory of frames.

        Returns a session_id.
        """
        with self._lock:
            self._ensure_models()
            session_id = str(uuid.uuid4())[:8]
            inference_state = self._video_predictor.init_state(video_path=frames_dir)
            frame_paths = sorted(Path(frames_dir).glob("*.jpg")) + sorted(Path(frames_dir).glob("*.png"))
            self._sessions[session_id] = {
                "inference_state": inference_state,
                "frames_dir": frames_dir,
                "frame_paths": frame_paths,
            }
            logger.info("SAM2 video session %s initialised with %d frames", session_id, len(frame_paths))
            return session_id

    def add_masks(
        self,
        session_id: str,
        frame_idx: int,
        mask_array: np.ndarray,
        object_ids: list[int],
    ) -> None:
        """Register masks for specific objects at a given frame in a video session."""
        with self._lock:
            self._ensure_models()
            sess = self._sessions.get(session_id)
            if sess is None:
                raise KeyError(f"Unknown session: {session_id}")

            inference_state = sess["inference_state"]
            for i, obj_id in enumerate(object_ids):
                mask = mask_array[i] if mask_array.ndim == 3 else mask_array
                self._video_predictor.add_new_mask(
                    inference_state=inference_state,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    mask=mask,
                )

    def propagate(
        self,
        session_id: str,
        start_frame: int = 0,
        num_frames: int | None = None,
        reverse: bool = False,
    ) -> list[dict[str, Any]]:
        """Propagate masks through the video and return per-frame results."""
        from zaiwu.services.common.rle import mask_to_rle

        with self._lock:
            self._ensure_models()
            sess = self._sessions.get(session_id)
            if sess is None:
                raise KeyError(f"Unknown session: {session_id}")

            inference_state = sess["inference_state"]
            results: list[dict[str, Any]] = []
            count = 0

            for frame_idx, object_ids, masks in self._video_predictor.propagate_in_video(
                inference_state,
                start_frame_idx=start_frame,
                reverse=reverse,
            ):
                if num_frames is not None and count >= num_frames:
                    break
                frame_masks: list[dict[str, Any]] = []
                for i, obj_id in enumerate(object_ids):
                    binary = (masks[i, 0] > 0.0).cpu().numpy().astype(np.uint8)
                    frame_masks.append({
                        "object_id": int(obj_id),
                        "mask_rle": mask_to_rle(binary),
                    })
                results.append({"frame_idx": int(frame_idx), "masks": frame_masks})
                count += 1

            return results

    def reset_video(self, session_id: str) -> None:
        """Reset a video session's state (memory bank)."""
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                raise KeyError(f"Unknown session: {session_id}")
            self._video_predictor.reset_state(sess["inference_state"])

    def get_inference_state(self, session_id: str) -> Any:
        sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError(f"Unknown session: {session_id}")
        return sess["inference_state"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_b64_image(b64_str: str) -> np.ndarray:
    import cv2
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, flags=1)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

def create_mcp_server(
    model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
    checkpoint: str = "",
    device: str = "auto",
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
    from zaiwu.services.common.rle import rle_to_mask

    runner = SAM2Runner(model_cfg=model_cfg, checkpoint=checkpoint, device=device)
    file_svc = FileService(storage_dir, max_upload_mb)
    queue_runtime: QueuedServiceRuntime | None = None

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("sam2", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    @mcp.tool()
    def sam2_info() -> dict[str, Any]:
        """Return SAM 2 model configuration and device."""
        payload = {"model_cfg": model_cfg, "checkpoint": checkpoint, "device": runner.device}
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    @mcp.tool()
    def segment_image(
        image_base64: str,
        boxes: list[list[float]],
        labels: list[str],
    ) -> dict[str, Any]:
        """Segment objects from box prompts in a single image.

        Args:
            image_base64: Base-64 JPEG/PNG image.
            boxes: List of ``[x1, y1, x2, y2]`` bounding boxes.
            labels: Corresponding class labels for each box.

        Returns:
            ``{masks: [{mask_rle, label, score}, ...]}``.
        """
        image = _decode_b64_image(image_base64)
        masks = runner.segment_image(image, boxes, labels)
        return {"masks": masks}

    @mcp.tool()
    def init_video(video_file_id: str) -> dict[str, Any]:
        """Extract frames from a video and initialise a SAM 2 video session.

        Upload the video via the file service first, then pass the file_id.

        Returns:
            ``{session_id: str, frame_count: int}``.
        """
        import cv2

        video_path = str(file_svc.resolve(video_file_id))
        frames_dir = tempfile.mkdtemp(prefix="sam2_frames_")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imwrite(str(Path(frames_dir) / f"{idx:06d}.jpg"), frame)
            idx += 1
        cap.release()

        session_id = runner.init_video(frames_dir)
        return {"session_id": session_id, "frame_count": idx}

    @mcp.tool()
    def add_masks(
        session_id: str,
        frame_idx: int,
        masks_rle: list[str],
        object_ids: list[int],
    ) -> dict[str, Any]:
        """Register masks for tracked objects at a specific frame.

        Args:
            session_id: Video session from ``init_video``.
            frame_idx: 0-based frame index.
            masks_rle: COCO RLE encoded masks (one per object).
            object_ids: Integer IDs for each mask.
        """
        mask_arrays = np.stack([rle_to_mask(rle) for rle in masks_rle])
        runner.add_masks(session_id, frame_idx, mask_arrays, object_ids)
        return {"ok": True}

    @mcp.tool()
    def propagate(
        session_id: str,
        start_frame: int = 0,
        num_frames: int | None = None,
        reverse: bool = False,
    ) -> dict[str, Any]:
        """Propagate masks through video frames.

        Args:
            session_id: Video session from ``init_video``.
            start_frame: Frame to start propagation from.
            num_frames: Maximum frames to propagate (None = all).
            reverse: Propagate backwards if True.

        Returns:
            ``{frames: [{frame_idx, masks: [{object_id, mask_rle}]}]}``.
        """
        frames = runner.propagate(session_id, start_frame, num_frames, reverse)
        return {"frames": frames}

    @mcp.tool()
    def reset_video(session_id: str) -> dict[str, Any]:
        """Reset a video session's tracking memory."""
        runner.reset_video(session_id)
        return {"ok": True}

    queue_runtime = QueuedServiceRuntime(
        service_id="services.sam2",
        jobs=JobManager(state_dir=job_state_dir),
        operations={
            "segment_image": segment_image,
            "propagate": propagate,
        },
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
    from zaiwu.platform.model_paths import resolve_path_setting
    _cfg = load_service_config(_pre_args.config, "sam2")

    parser = argparse.ArgumentParser(description="SAM 2 MCP server.")
    parser.add_argument("--config", default=None, metavar="FILE")
    parser.add_argument("--model-cfg", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--storage-dir", type=str, default="/tmp/zaiwu/files")
    parser.add_argument("--max-upload-mb", type=int, default=500)
    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    args.checkpoint = resolve_path_setting("sam2", "checkpoint", args.checkpoint, config_path=args.config)
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp_server = create_mcp_server(
        model_cfg=args.model_cfg,
        checkpoint=args.checkpoint,
        device=args.device,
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
