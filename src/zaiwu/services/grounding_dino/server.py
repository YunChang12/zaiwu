"""
Grounding DINO MCP Server — open-vocabulary object detection.

Uses ``IDEA-Research/grounding-dino-tiny`` (HuggingFace transformers) for
zero-shot detection driven by free-form text prompts.

Usage::

    python -m zaiwu.services.grounding_dino.server \\
        --model-name IDEA-Research/grounding-dino-tiny \\
        [--device auto] [--port 19007]
"""
from __future__ import annotations

import argparse
import base64
import logging
import threading
from typing import Any

import numpy as np

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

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
# GroundingDINORunner
# ---------------------------------------------------------------------------

class GroundingDINORunner:
    """Stateless open-vocabulary detector backed by Grounding DINO."""

    def __init__(self, model_name: str, device: str = "auto") -> None:
        self._model_name = model_name
        self._device = _select_device() if device == "auto" else device
        self._model = None
        self._processor = None
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        return self._device

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        logger.info("Loading Grounding DINO model: %s on %s", self._model_name, self._device)
        self._processor = AutoProcessor.from_pretrained(self._model_name)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self._model_name)
        self._model.to(self._device)
        self._model.eval()
        logger.info("Grounding DINO ready on %s", self._device)

    def detect(
        self,
        image: np.ndarray,
        text_prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Detect objects matching *text_prompt* in an RGB image.

        Returns a list of ``{bbox: [x1,y1,x2,y2], label: str, score: float}``.
        """
        import torch
        from PIL import Image

        with self._lock:
            self._ensure_model()

            pil_img = Image.fromarray(image)
            inputs = self._processor(images=pil_img, text=text_prompt, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)

            w, h = pil_img.size
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(h, w)],
            )[0]

        detections: list[dict[str, Any]] = []
        boxes = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()
        labels = results.get("labels", results.get("text", []))
        # labels may be a list of strings from the processor
        if hasattr(labels, "tolist"):
            labels = labels.tolist()

        for i in range(len(boxes)):
            detections.append({
                "bbox": [float(v) for v in boxes[i]],
                "label": str(labels[i]).strip().rstrip(".") if i < len(labels) else "object",
                "score": float(scores[i]),
            })
        return detections


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_b64_image(b64_str: str) -> np.ndarray:
    """Decode a base-64 encoded image (JPEG/PNG) → RGB numpy array."""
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
    model_name: str = "IDEA-Research/grounding-dino-tiny",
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

    runner = GroundingDINORunner(model_name=model_name, device=device)
    file_svc = FileService(storage_dir, max_upload_mb)
    queue_runtime: QueuedServiceRuntime | None = None

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("grounding-dino", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    @mcp.tool()
    def grounding_dino_info() -> dict[str, Any]:
        """Return model and device information."""
        payload = {"model_name": model_name, "device": runner.device}
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    @mcp.tool()
    def detect(
        image_base64: str,
        text_prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Detect objects matching *text_prompt* in a base-64 encoded image.

        Args:
            image_base64: Base-64 JPEG/PNG image.
            text_prompt: Dot-separated labels, e.g. ``"cup. bottle. person."``.
            box_threshold: Minimum box confidence.
            text_threshold: Minimum text confidence.

        Returns:
            ``{detections: [{bbox, label, score}, ...]}``.
        """
        image = _decode_b64_image(image_base64)
        dets = runner.detect(image, text_prompt, box_threshold, text_threshold)
        return {"detections": dets}

    queue_runtime = QueuedServiceRuntime(
        service_id="services.grounding_dino",
        jobs=JobManager(state_dir=job_state_dir),
        operations={"detect": detect},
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
    from zaiwu.platform.model_paths import resolve_model_setting
    _cfg = load_service_config(_pre_args.config, "grounding_dino")

    parser = argparse.ArgumentParser(description="Grounding DINO MCP server.")
    parser.add_argument("--config", default=None, metavar="FILE")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--storage-dir", type=str, default="/tmp/zaiwu/files")
    parser.add_argument("--max-upload-mb", type=int, default=500)
    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    args.model_name = resolve_model_setting("grounding_dino", "model_name", args.model_name, config_path=args.config)
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp_server = create_mcp_server(
        model_name=args.model_name,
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
