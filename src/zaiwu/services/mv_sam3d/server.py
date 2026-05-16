"""
MV-SAM3D MCP Server.

Uses the MV-SAM3D repository (thirdparty/MV-SAM3D) to perform multi-view
3D object reconstruction with attention-weighted fusion.

Takes multiple images + optional masks of an object from different views,
produces PLY (gaussian splat) and GLB (mesh) outputs.

Usage:
    python -m zaiwu.services.mv_sam3d.server \\
        --mv-sam3d-repo thirdparty/MV-SAM3D \\
        [--device cuda] \\
        [--output-dir /tmp/zaiwu/runs/mv_sam3d_meshes]
"""
from __future__ import annotations

import argparse
import base64
import logging
import os
import sys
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
# Internal helpers
# ---------------------------------------------------------------------------

def _decode_image(image_base64: str) -> np.ndarray:
    """Decode a base-64-encoded JPEG/PNG into an RGB NumPy array."""
    raw = base64.b64decode(image_base64)
    return np.asarray(Image.open(BytesIO(raw)).convert("RGB"))


def _decode_mask(mask_base64: str) -> np.ndarray:
    """Decode a base-64-encoded mask into a boolean NumPy array (H, W)."""
    raw = base64.b64decode(mask_base64)
    img = Image.open(BytesIO(raw))
    arr = np.asarray(img)
    if arr.ndim == 3:
        # Use alpha channel if RGBA, otherwise average channels
        if arr.shape[2] >= 4:
            return arr[..., 3] > 0
        return arr.mean(axis=2) > 127
    return arr > 127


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
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

def create_mcp_server(
    mv_sam3d_repo: str,
    device: str = "cuda",
    output_dir: str = "/tmp/zaiwu/runs/mv_sam3d_meshes",
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 500,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
):
    """Build and return a FastMCP server for MV-SAM3D reconstruction."""
    from mcp.server.fastmcp import FastMCP
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes

    repo_path = Path(mv_sam3d_repo).resolve()
    if not repo_path.exists():
        raise RuntimeError(f"MV-SAM3D repository not found at {repo_path}")

    config_path = repo_path / "checkpoints" / "hf" / "pipeline.yaml"
    if not config_path.exists():
        raise RuntimeError(
            f"MV-SAM3D pipeline config not found at {config_path}. "
            "Ensure checkpoints are downloaded."
        )

    out_path = Path(output_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    # Add MV-SAM3D paths so its modules can be imported
    for p in [str(repo_path), str(repo_path / "notebook")]:
        if p not in sys.path:
            sys.path.insert(0, p)

    # Set working directory context for MV-SAM3D (it uses relative paths for checkpoints)
    original_cwd = os.getcwd()

    logger.info(
        "Initializing MV-SAM3D from repo=%s device=%s",
        repo_path, device,
    )

    state_lock = threading.RLock()
    inference_state: dict[str, Any] = {}

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    file_svc = FileService(storage_dir, max_upload_mb)
    mcp = FastMCP("mv-reconstruction", **kwargs)
    queue_runtime: QueuedServiceRuntime | None = None

    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    # ------------------------------------------------------------------
    def _stub_optional_deps() -> None:
        """Stub out visualization/interactive modules that inference.py
        imports at module level but are not needed for reconstruction."""
        import types

        if "CONDA_PREFIX" not in os.environ:
            os.environ["CONDA_PREFIX"] = os.environ.get("CUDA_HOME", "/usr/local/cuda")

        def _make(name: str, attrs: dict | None = None) -> None:
            if name in sys.modules:
                return
            mod = types.ModuleType(name)
            for k, v in (attrs or {}).items():
                setattr(mod, k, v)
            sys.modules[name] = mod

        _make("sam3d_objects.utils.visualization", {"SceneVisualizer": None})
        _make("sam3d_objects.utils.visualization.scene_visualizer", {"SceneVisualizer": None})
        _make("seaborn", {"color_palette": lambda *a, **kw: []})

        class _GrStub:
            class Blocks:
                def __enter__(self): return self
                def __exit__(self, *a): pass
            @staticmethod
            def Markdown(*a, **kw): pass
            @staticmethod
            def Model3D(*a, **kw): pass

        _make("gradio", {"Blocks": _GrStub.Blocks, "Markdown": _GrStub.Markdown, "Model3D": _GrStub.Model3D})
        # Do NOT stub top-level "kaolin" — it's a real package needed by the core
        # pipeline. Only stub specific visualization submodules if missing.
        try:
            from kaolin.visualize import IpyTurntableVisualizer  # noqa: F401
        except (ImportError, ModuleNotFoundError):
            _make("kaolin.visualize", {"IpyTurntableVisualizer": None})
        try:
            from kaolin.render.camera import Camera  # noqa: F401
        except (ImportError, ModuleNotFoundError):
            _make("kaolin.render", {})
            _make("kaolin.render.camera", {"Camera": None, "CameraExtrinsics": None, "PinholeIntrinsics": None})

    # ------------------------------------------------------------------
    def _ensure_pipeline() -> Any:
        """Lazily load the Inference pipeline (heavy, ~5-10GB model)."""
        if "inference" not in inference_state:
            saved_cwd = os.getcwd()
            try:
                os.chdir(str(repo_path))
                os.environ.setdefault("LIDRA_SKIP_INIT", "true")
                _stub_optional_deps()

                from inference import Inference
                inference_obj = Inference(str(config_path), compile=False)

                # Ensure pytorch3d rendering engine
                if hasattr(inference_obj._pipeline, "rendering_engine"):
                    inference_obj._pipeline.rendering_engine = "pytorch3d"

                inference_state["inference"] = inference_obj
                logger.info("MV-SAM3D pipeline loaded successfully")
            finally:
                os.chdir(saved_cwd)
        return inference_state["inference"]

    # ------------------------------------------------------------------
    @mcp.tool()
    def mv_sam3d_info() -> dict[str, Any]:
        """Return configuration and status of the MV-SAM3D service."""
        loaded = "inference" in inference_state
        payload = {
            "backend": "mv-sam3d",
            "repo": str(repo_path),
            "config": str(config_path),
            "device": device,
            "output_dir": str(out_path),
            "model_loaded": loaded,
        }
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    # ------------------------------------------------------------------
    @mcp.tool()
    def mv_sam3d_reconstruct(
        images_base64: list[str],
        masks_base64: list[str] | None = None,
        seed: int = 42,
        stage1_steps: int = 50,
        stage2_steps: int = 25,
    ) -> dict[str, Any]:
        """
        Reconstruct a 3D object from multiple views using MV-SAM3D.

        Args:
            images_base64: List of base-64-encoded images (2-8 views, JPEG or PNG).
            masks_base64: Optional list of base-64-encoded masks (same length as
                images_base64). Each mask should be a grayscale or RGBA image where
                non-zero pixels indicate the object region. If not provided, the
                entire image is used as the object region.
            seed: Random seed for reproducibility.
            stage1_steps: Number of diffusion steps for shape generation.
            stage2_steps: Number of diffusion steps for texture generation.

        Returns:
            Dictionary with "files" key listing saved mesh file_ids.
        """
        if len(images_base64) < 1:
            raise ValueError("At least 1 image is required")

        # Decode images
        view_images = [_decode_image(b64) for b64 in images_base64]

        # Decode or generate masks
        if masks_base64 is not None:
            if len(masks_base64) != len(images_base64):
                raise ValueError(
                    f"Number of masks ({len(masks_base64)}) must match "
                    f"number of images ({len(images_base64)})"
                )
            view_masks = [_decode_mask(b64) for b64 in masks_base64]
        else:
            # Full-image masks (entire image is the object)
            view_masks = [
                np.ones((img.shape[0], img.shape[1]), dtype=bool)
                for img in view_images
            ]

        num_views = len(view_images)
        logger.info(
            "mv_sam3d_reconstruct: %d views, seed=%d, "
            "stage1_steps=%d, stage2_steps=%d",
            num_views, seed, stage1_steps, stage2_steps,
        )

        with state_lock:
            inference_obj = _ensure_pipeline()

            saved_cwd = os.getcwd()
            try:
                os.chdir(str(repo_path))

                is_single = num_views == 1
                if is_single:
                    # Single-view: use standard pipeline
                    image = view_images[0]
                    mask = view_masks[0]
                    rgba = np.concatenate(
                        [image[..., :3], (mask.astype(np.uint8) * 255)[..., None]],
                        axis=-1,
                    )
                    result = inference_obj._pipeline.run(
                        rgba,
                        None,
                        seed=seed,
                        stage1_only=False,
                        with_mesh_postprocess=False,
                        with_texture_baking=False,
                        use_vertex_color=True,
                        stage1_inference_steps=stage1_steps,
                        stage2_inference_steps=stage2_steps,
                        decode_formats=["gaussian", "mesh"],
                    )
                else:
                    # Multi-view: use weighted multi-view pipeline
                    result = inference_obj._pipeline.run_multi_view(
                        view_images=view_images,
                        view_masks=view_masks,
                        view_pointmaps=None,
                        seed=seed,
                        mode="multidiffusion",
                        stage1_inference_steps=stage1_steps,
                        stage2_inference_steps=stage2_steps,
                        decode_formats=["gaussian", "mesh"],
                        with_mesh_postprocess=False,
                        with_texture_baking=False,
                        use_vertex_color=True,
                        # Enable default entropy-based weighting
                        ss_weighting=True,
                        ss_entropy_layer=9,
                        ss_entropy_alpha=30.0,
                        ss_warmup_steps=1,
                    )
            finally:
                os.chdir(saved_cwd)

        # Save outputs
        request_id = uuid4().hex
        request_dir = out_path / request_id
        request_dir.mkdir(parents=True, exist_ok=True)

        saved: list[dict[str, str]] = []

        # Save gaussian splat → PLY
        gs = result.get("gs") or (
            result["gaussian"][0]
            if isinstance(result.get("gaussian"), list) and result["gaussian"]
            else None
        )
        if gs is not None and hasattr(gs, "save_ply"):
            ply_path = request_dir / "object.ply"
            gs.save_ply(str(ply_path))
            ply_file_id = file_svc.save_output(ply_path)
            saved.append({"format": "ply", "file_id": ply_file_id})
            logger.info("PLY saved as %s", ply_file_id)

        # Save mesh → GLB
        glb = result.get("glb") or result.get("mesh")
        if glb is not None and hasattr(glb, "export"):
            glb_path = request_dir / "object.glb"
            glb.export(str(glb_path))
            glb_file_id = file_svc.save_output(glb_path)
            saved.append({"format": "glb", "file_id": glb_file_id})
            logger.info("GLB saved as %s", glb_file_id)

        if not saved:
            raise ValueError(
                "No exportable mesh files were produced. "
                "Check server logs for inference errors."
            )

        return {
            "request_id": request_id,
            "num_views": num_views,
            "seed": seed,
            "files": saved,
        }

    # Background warmup
    def _background_warmup() -> None:
        try:
            logger.info("Pre-warming MV-SAM3D pipeline (this may take several minutes)...")
            with state_lock:
                _ensure_pipeline()
            logger.info("MV-SAM3D pipeline warm-up complete.")
        except Exception:
            logger.exception("MV-SAM3D warm-up failed; first reconstruct call may be slow.")

    threading.Thread(target=_background_warmup, daemon=True, name="mv-sam3d-warmup").start()

    queue_runtime = QueuedServiceRuntime(
        service_id="services.mv_sam3d",
        jobs=JobManager(state_dir=job_state_dir),
        operations={"mv_sam3d_reconstruct": mv_sam3d_reconstruct},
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
    _cfg = load_service_config(_pre_args.config, "mv_sam3d")

    parser = argparse.ArgumentParser(
        description="MV-SAM3D MCP server."
    )
    parser.add_argument(
        "--config", default=None, metavar="FILE",
        help="TOML config file path (default: ~/.zaiwu/config.toml, section [mv_sam3d]).",
    )
    parser.add_argument(
        "--mv-sam3d-repo", type=str, default=None,
        help="Path to the MV-SAM3D repository (thirdparty/MV-SAM3D).",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Torch device, e.g. 'cuda', 'cuda:1', 'cpu' (default: cuda).",
    )
    parser.add_argument(
        "--output-dir", type=str, default="/tmp/zaiwu/runs/mv_sam3d_meshes",
        help="Directory to save generated mesh files (default: /tmp/zaiwu/runs/mv_sam3d_meshes).",
    )
    parser.add_argument(
        "--port", type=int, default=None,
        help="Port for SSE transport. If not provided, stdio transport is used.",
    )
    parser.add_argument(
        "--host", type=str, default="127.0.0.1",
        help="Host for SSE server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--storage-dir", type=str, default="/tmp/zaiwu/files",
        help="Root directory for file service storage (default: /tmp/zaiwu/files).",
    )
    parser.add_argument(
        "--max-upload-mb", type=int, default=500,
        help="Maximum file upload size in MB (default: 500).",
    )
    parser.add_argument(
        "--venv", type=str, default=None,
        help="Path to a virtual environment (used by zaiwu-unified).",
    )
    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    if not args.mv_sam3d_repo:
        logger.error(
            "--mv-sam3d-repo is required "
            "(or set mv_sam3d_repo in [mv_sam3d] of your config file)."
        )
        sys.exit(1)
    mcp_server = create_mcp_server(
        mv_sam3d_repo=args.mv_sam3d_repo,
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
