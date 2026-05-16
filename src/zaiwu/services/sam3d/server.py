"""
SAM3D MCP Server.

Uses the ``sam3d`` pip package directly (no Docker) to perform:
  - 3-D human body reconstruction  → reconstruct_body
  - 3-D object reconstruction       → reconstruct_objects
  - Service info                    → reconstruction_info

Usage:
    python -m zaiwu.services.sam3d.server \\
        --workspace-dir ~/.zaiwu/models/sam3d \\
        [--device cuda] \\
        [--output-dir /tmp/zaiwu/runs/sam3d_meshes]
"""
from __future__ import annotations

import argparse
import base64
import logging
import shutil
import tempfile
import threading
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers (mirrors sam3d.service without the HTTP layer)
# ---------------------------------------------------------------------------

def _decode_image(image_base64: str) -> np.ndarray:
    """Decode a base-64-encoded JPEG/PNG into an RGB NumPy array."""
    raw = base64.b64decode(image_base64)
    return np.asarray(Image.open(BytesIO(raw)).convert("RGB"))


def _to_jsonable(value: Any) -> Any:
    """Recursively convert numpy types / paths to JSON-native types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "__dict__"):
        data = {
            k: _to_jsonable(v)
            for k, v in vars(value).items()
            if not k.startswith("_")
        }
        if data:
            data["__type__"] = type(value).__name__
            return data
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _is_accelerator(device: str) -> bool:
    d = (device or "").strip().lower()
    return d.startswith("cuda") or d.startswith("mps")


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

def create_mcp_server(
    workspace_dir: str,
    device: str = "cuda",
    output_dir: str = "/tmp/zaiwu/runs/sam3d_meshes",
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 500,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
):
    """Build and return a FastMCP server for space reconstruction."""
    import os
    os.environ["TORCH_HOME"] = str(Path(workspace_dir) / "torch")

    from mcp.server.fastmcp import FastMCP
    from sam3d.api import SAM3D
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes

    out_path = Path(output_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Initializing SAM3D from workspace_dir=%s device=%s",
        workspace_dir, device,
    )
    state_lock = threading.RLock()
    sam3d = SAM3D.from_defaults(workspace_dir=workspace_dir, device=device)

    kwargs = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    file_svc = FileService(storage_dir, max_upload_mb)
    queue_runtime: QueuedServiceRuntime | None = None

    mcp = FastMCP("space-reconstruction", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    # ------------------------------------------------------------------
    @mcp.tool()
    def reconstruction_info() -> dict[str, Any]:
        """Return configuration / info of the loaded sam3d instance."""
        with state_lock:
            info = _to_jsonable(sam3d.info())
        if isinstance(info, dict):
            info["device"] = device
            if queue_runtime is not None:
                info["jobs"] = queue_runtime.worker_status()
        return info

    # ------------------------------------------------------------------
    @mcp.tool()
    def reconstruct_body(
        image_base64: str,
        bboxes: list[list[float]] | None = None,
        masks: list[list[list[float]]] | None = None,
        cam_int: list[list[float]] | None = None,
        bbox_thr: float = 0.5,
        nms_thr: float = 0.3,
        use_mask: bool = False,
        inference_type: str = "full",
    ) -> dict[str, Any]:
        """
        Reconstruct 3-D human body pose/mesh from a single image.

        Args:
            image_base64: Base-64-encoded image (JPEG or PNG).
            bboxes: Optional list of bounding boxes [[x1,y1,x2,y2], …].
            masks: Optional list of binary masks (H×W float lists).
            cam_int: Optional 3×3 camera intrinsics matrix.
            bbox_thr: Bounding-box confidence threshold.
            nms_thr: NMS IoU threshold.
            use_mask: Whether to use provided masks instead of detected ones.
            inference_type: "full" or "depth_only".

        Returns:
            JSON-serialisable result from sam3d.predict_body.
        """
        image = _decode_image(image_base64)
        np_bboxes = np.asarray(bboxes, dtype=np.float32) if bboxes is not None else None
        np_masks = np.asarray(masks, dtype=np.float32) if masks is not None else None
        np_cam_int = np.asarray(cam_int, dtype=np.float32) if cam_int is not None else None

        with state_lock:
            out = sam3d.predict_body(
                image=image,
                bboxes=np_bboxes,
                masks=np_masks,
                cam_int=np_cam_int,
                bbox_thr=bbox_thr,
                nms_thr=nms_thr,
                use_mask=use_mask,
                inference_type=inference_type,
            )
        return _to_jsonable(out)

    # ------------------------------------------------------------------
    @mcp.tool()
    def reconstruct_objects(
        image_base64: str,
        bbox_normalized: list[float] | None = None,
        mask: list[list[float]] | None = None,
        mask_rle: str | None = None,
        seed: int | None = None,
        pointmap: list[list[list[float]]] | None = None,
    ) -> dict[str, Any]:
        """
        Reconstruct a 3-D object mesh (gaussian splat → .ply / .glb) from
        an image and an object region.

        Prefer passing ``mask_rle`` (COCO RLE JSON string) for precise per-pixel
        segmentation.  Falls back to ``bbox_normalized`` (4 floats [x1, y1, x2, y2]
        in [0, 1]) or a dense ``mask`` array if RLE is unavailable.
        If none are provided, the full image is used.

        Args:
            image_base64:   Base-64-encoded image (JPEG or PNG).
            bbox_normalized: [x1, y1, x2, y2] in normalised [0, 1] coordinates.
            mask:           2-D float mask (H×W) — used when bbox/rle not provided.
            mask_rle:       COCO RLE JSON string — preferred over bbox/mask.
            seed:           Optional random seed for reproducibility.
            pointmap:       Optional H×W×3 point-cloud prior.

        Returns:
            Dictionary with "files" key listing saved mesh file_ids.
        """
        image = _decode_image(image_base64)
        h, w = image.shape[:2]

        if mask_rle is not None:
            try:
                import json as _json
                from pycocotools import mask as _mask_util  # type: ignore[import]
                rle = _json.loads(mask_rle)
                np_mask = _mask_util.decode(rle).astype(np.float32)
            except Exception as exc:
                logger.warning("mask_rle decode failed, falling back to bbox: %s", exc)
                np_mask = None
        else:
            np_mask = None

        if np_mask is None:
            if bbox_normalized is not None:
                if len(bbox_normalized) != 4:
                    raise ValueError("bbox_normalized must have exactly 4 values [x1, y1, x2, y2]")
                x1 = max(0, int(round(bbox_normalized[0] * w)))
                y1 = max(0, int(round(bbox_normalized[1] * h)))
                x2 = min(w, int(round(bbox_normalized[2] * w)))
                y2 = min(h, int(round(bbox_normalized[3] * h)))
                np_mask = np.zeros((h, w), dtype=np.float32)
                np_mask[y1:y2, x1:x2] = 1.0
            elif mask is not None:
                np_mask = np.asarray(mask, dtype=np.float32)
            else:
                np_mask = np.ones((h, w), dtype=np.float32)

        np_pointmap = np.asarray(pointmap, dtype=np.float32) if pointmap is not None else None

        with state_lock:
            out = sam3d.predict_objects(
                image=image,
                mask=np_mask,
                seed=seed,
                pointmap=np_pointmap,
            )

        request_id = uuid4().hex
        request_dir = out_path / request_id
        request_dir.mkdir(parents=True, exist_ok=True)

        saved: list[dict[str, Any]] = []
        ply_entry: dict[str, Any] | None = None
        glb_entry: dict[str, Any] | None = None

        # Save gaussian splat → PLY
        gaussian = out.get("gaussian_splat")
        if gaussian is not None and hasattr(gaussian, "save_ply"):
            ply_path = request_dir / "object.ply"
            gaussian.save_ply(str(ply_path))
            ply_file_id = file_svc.save_output(ply_path)
            ply_entry = {
                "format": "ply",
                "file_id": ply_file_id,
                "artifact_role": "gaussian_splat",
                "is_primary": False,
            }
            saved.append(ply_entry)
            logger.info("PLY saved as %s", ply_file_id)

        # Save raw GLB if available
        raw_outputs = out.get("raw")
        glb_obj = raw_outputs.get("glb") if isinstance(raw_outputs, dict) else None
        if glb_obj is not None and hasattr(glb_obj, "export"):
            glb_path = request_dir / "object.glb"
            glb_obj.export(str(glb_path))
            glb_file_id = file_svc.save_output(glb_path)
            glb_entry = {
                "format": "glb",
                "file_id": glb_file_id,
                "artifact_role": "surface_mesh",
                "is_primary": False,
            }
            saved.append(glb_entry)
            logger.info("GLB saved as %s", glb_file_id)

        if not saved:
            raise ValueError("No exportable mesh files were produced for object prediction.")

        preferred_mesh = glb_entry or ply_entry
        if preferred_mesh is not None:
            preferred_mesh["is_primary"] = True
        if glb_entry is None:
            logger.warning(
                "SAM3D object prediction produced no GLB surface mesh; "
                "falling back to PLY gaussian splat output."
            )

        # Clean up the local request directory — files are now in the file service.
        try:
            shutil.rmtree(request_dir, ignore_errors=True)
        except Exception:
            pass

        outputs = ([glb_entry] if glb_entry is not None else []) + (
            [ply_entry] if ply_entry is not None else []
        )
        return {
            "request_id": request_id,
            "files": saved,
            "outputs": outputs,
            "preferred_mesh": preferred_mesh,
            "primary_mesh": preferred_mesh,
            "mesh_file_id": preferred_mesh["file_id"] if preferred_mesh is not None else None,
            "metadata": {
                "image_width": int(w),
                "image_height": int(h),
                "mask_pixels": int(np.count_nonzero(np_mask > 0.5)),
                "mask_area_ratio": float(np.count_nonzero(np_mask > 0.5) / max(1, h * w)),
                "has_ply": ply_entry is not None,
                "has_glb": glb_entry is not None,
                "preferred_format": preferred_mesh["format"] if preferred_mesh is not None else None,
            },
        }

    # Pre-warm the SAM3D objects model in a background thread so the first
    # reconstruct_objects call doesn't hit a cold-start delay.
    def _background_warmup() -> None:
        try:
            logger.info(
                "Pre-warming SAM3D objects model on %s in background "
                "(this may take several minutes on first run)...",
                device,
            )
            with state_lock:
                sam3d._ensure_objects()  # type: ignore[attr-defined]
            logger.info("SAM3D objects model warm-up complete.")
        except Exception:
            logger.exception("SAM3D objects warm-up failed; first reconstruct call may be slow.")

    threading.Thread(target=_background_warmup, daemon=True, name="sam3d-warmup").start()

    queue_runtime = QueuedServiceRuntime(
        service_id="services.sam3d",
        jobs=JobManager(state_dir=job_state_dir),
        operations={
            "reconstruct_body": reconstruct_body,
            "reconstruct_objects": reconstruct_objects,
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
    _cfg = load_service_config(_pre_args.config, "sam3d")

    parser = argparse.ArgumentParser(
        description="SAM3D MCP server."
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="TOML config file path (default: ~/.zaiwu/config.toml, section [sam3d]).",
    )
    parser.add_argument(
        "--workspace-dir",
        type=str,
        default=None,
        help="Directory containing sam3d model checkpoints (body + objects).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device to use, e.g. 'cuda', 'cuda:1', 'cpu' (default: cuda).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/zaiwu/runs/sam3d_meshes",
        help="Local directory to save generated mesh files (default: /tmp/zaiwu/runs/sam3d_meshes).",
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
        "sam3d",
        "workspace_dir",
        args.workspace_dir,
        config_path=args.config,
    )
    return args


def main() -> None:
    import sys
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    if not args.workspace_dir:
        logger.error(
            "--workspace-dir is required "
            "(or set workspace_dir in [sam3d] of your config file)."
        )
        sys.exit(1)
    mcp_server = create_mcp_server(
        workspace_dir=args.workspace_dir,
        device=args.device,
        output_dir=args.output_dir,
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
