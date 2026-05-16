"""Hunyuan3D image-to-mesh MCP service.

This service covers the first replacement slice for SAM3D: single-image object
mesh generation. It accepts either a full image or a coarse object region, runs
Hunyuan3D's shape generation pipeline, and optionally runs the Hunyuan3D paint
pipeline when ``with_texture=True``.
"""
from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import platform
import shutil
import types
import sys
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)

SERVICE_ID = "services.hunyuan3d_image2mesh"
DEFAULT_MODEL = "tencent/Hunyuan3D-2.1"
DEFAULT_MODEL_SUBFOLDER = "hunyuan3d-dit-v2-1"
DEFAULT_PAINT_MODEL_SUBFOLDER = "hunyuan3d-paintpbr-v2-1"
DEFAULT_TEXTURE_MAX_NUM_VIEW = 6
DEFAULT_TEXTURE_RESOLUTION = 512
SUPPORTED_FORMATS = {"glb", "obj", "ply", "stl"}


def _decode_image(image_base64: str) -> Image.Image:
    raw = base64.b64decode(image_base64)
    return Image.open(io.BytesIO(raw)).convert("RGBA")


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return f"cuda:{torch.cuda.current_device()}"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        logger.exception("Failed to auto-detect torch device; falling back to CPU.")
    return "cpu"


def _resolve_torch_dtype(dtype: str, device: str) -> Any:
    import torch

    normalized = (dtype or "auto").strip().lower()
    if normalized in {"auto", ""}:
        return torch.float16 if device.startswith(("cuda", "mps")) else torch.float32
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp32", "float32", "full"}:
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {dtype}")


def _load_image_from_file_id(file_svc: Any, image_file_id: str) -> Image.Image:
    image_path = file_svc.resolve(image_file_id)
    return Image.open(image_path).convert("RGBA")


def _mask_from_rle(mask_rle: str) -> Image.Image:
    import json

    import numpy as np
    from pycocotools import mask as mask_util  # type: ignore[import]

    rle = json.loads(mask_rle)
    mask = mask_util.decode(rle)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = (mask > 0).astype("uint8") * 255
    return Image.fromarray(mask, mode="L")


def _mask_from_dense(mask: list[list[float]]) -> Image.Image:
    import numpy as np

    arr = np.asarray(mask, dtype="float32")
    if arr.ndim != 2:
        raise ValueError("mask must be a 2-D array.")
    arr = (arr > 0.5).astype("uint8") * 255
    return Image.fromarray(arr, mode="L")


def _bbox_mask(size: tuple[int, int], bbox_normalized: list[float]) -> Image.Image:
    if len(bbox_normalized) != 4:
        raise ValueError("bbox_normalized must have exactly 4 values [x1, y1, x2, y2].")
    w, h = size
    x1 = max(0, min(w, int(round(float(bbox_normalized[0]) * w))))
    y1 = max(0, min(h, int(round(float(bbox_normalized[1]) * h))))
    x2 = max(0, min(w, int(round(float(bbox_normalized[2]) * w))))
    y2 = max(0, min(h, int(round(float(bbox_normalized[3]) * h))))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_normalized describes an empty region.")
    mask = Image.new("L", size, 0)
    mask.paste(255, (x1, y1, x2, y2))
    return mask


def _alpha_crop(image: Image.Image, mask: Image.Image | None) -> tuple[Image.Image, dict[str, Any]]:
    """Apply a mask as alpha and crop to its non-empty bounding box."""
    if mask is None:
        return image.convert("RGBA"), {
            "mask_pixels": None,
            "mask_area_ratio": None,
            "crop_box": [0, 0, image.width, image.height],
        }

    import numpy as np

    mask = mask.resize(image.size, Image.Resampling.NEAREST).convert("L")
    mask_arr = np.asarray(mask)
    ys, xs = np.nonzero(mask_arr > 0)
    mask_pixels = int(len(xs))
    if mask_pixels == 0:
        raise ValueError("Provided mask is empty.")

    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max()) + 1
    y2 = int(ys.max()) + 1
    rgba = image.convert("RGBA")
    rgba.putalpha(mask)
    cropped = rgba.crop((x1, y1, x2, y2))
    return cropped, {
        "mask_pixels": mask_pixels,
        "mask_area_ratio": float(mask_pixels / max(1, image.width * image.height)),
        "crop_box": [x1, y1, x2, y2],
    }


def _load_pipeline_class() -> Any:
    try:
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
        return Hunyuan3DDiTFlowMatchingPipeline
    except ImportError:
        pass
    try:
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        return Hunyuan3DDiTFlowMatchingPipeline
    except ImportError as exc:
        raise RuntimeError(
            "Hunyuan3D image-to-mesh dependencies are not installed. "
            "Install the Hunyuan3D package in this service's virtual environment."
        ) from exc


def _export_mesh(mesh: Any, output_path: Path) -> None:
    if hasattr(mesh, "export"):
        mesh.export(str(output_path))
        return
    if hasattr(mesh, "save"):
        mesh.save(str(output_path))
        return
    raise TypeError(f"Hunyuan3D returned an unsupported mesh object: {type(mesh).__name__}")


def _prepend_syspath(path: Path) -> None:
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)


def _module_import_status(module_name: str, extra_paths: list[Path] | None = None) -> dict[str, Any]:
    previous_path = list(sys.path)
    try:
        for path in reversed(extra_paths or []):
            _prepend_syspath(path)
        if module_name.startswith(("custom_rasterizer", "DifferentiableRenderer")):
            import torch  # noqa: F401
        try:
            module = __import__(module_name)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return {"ok": True, "path": getattr(module, "__file__", None)}
    finally:
        sys.path[:] = previous_path


def _has_local_dino_checkpoint(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    has_processor = any((path / name).exists() for name in ("preprocessor_config.json", "processor_config.json"))
    has_config = (path / "config.json").exists()
    has_weights = any((path / name).exists() for name in ("model.safetensors", "pytorch_model.bin"))
    return has_processor and has_config and has_weights


def _format_missing_texture_deps(missing: list[str]) -> str:
    joined = ", ".join(missing)
    return (
        "Hunyuan3D texture generation dependencies are incomplete. "
        f"Missing/unusable: {joined}. Install the full Hunyuan3D-2.1 hy3dpaint tree, "
        "build hy3dpaint/custom_rasterizer and hy3dpaint/DifferentiableRenderer for the "
        "same Python ABI as this service, install bpy, and download "
        "hy3dpaint/ckpt/RealESRGAN_x4plus.pth."
    )


def _install_optional_texture_fallbacks(realesrgan_ckpt_path: Path | None = None) -> None:
    if "DifferentiableRenderer.mesh_inpaint_processor" not in sys.modules:
        try:
            __import__("DifferentiableRenderer.mesh_inpaint_processor")
        except Exception:
            mesh_inpaint_module = types.ModuleType("DifferentiableRenderer.mesh_inpaint_processor")

            def _mesh_vertice_inpaint(texture: Any, mask: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
                return texture, mask

            mesh_inpaint_module.meshVerticeInpaint = _mesh_vertice_inpaint
            sys.modules["DifferentiableRenderer.mesh_inpaint_processor"] = mesh_inpaint_module

    if "bpy" not in sys.modules:
        try:
            __import__("bpy")
        except Exception:
            bpy_module = types.ModuleType("bpy")
            sys.modules["bpy"] = bpy_module

    use_super_resolution_fallback = bool(
        realesrgan_ckpt_path is not None and not realesrgan_ckpt_path.exists()
    )
    if use_super_resolution_fallback:
        logger.warning(
            "RealESRGAN checkpoint %s is missing; using identity super-resolution fallback.",
            realesrgan_ckpt_path,
        )

    if "realesrgan" not in sys.modules or use_super_resolution_fallback:
        try:
            if use_super_resolution_fallback:
                raise ImportError("RealESRGAN checkpoint is missing")
            __import__("realesrgan")
        except Exception:
            realesrgan_module = types.ModuleType("realesrgan")

            class _IdentityRealESRGANer:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    pass

                def enhance(self, image: Any) -> tuple[Any, None]:
                    return image, None

            realesrgan_module.RealESRGANer = _IdentityRealESRGANer
            sys.modules["realesrgan"] = realesrgan_module

    if "basicsr.archs.rrdbnet_arch" not in sys.modules or use_super_resolution_fallback:
        try:
            if use_super_resolution_fallback:
                raise ImportError("RealESRGAN checkpoint is missing")
            __import__("basicsr.archs.rrdbnet_arch")
        except Exception:
            basicsr_module = sys.modules.setdefault("basicsr", types.ModuleType("basicsr"))
            archs_module = sys.modules.setdefault("basicsr.archs", types.ModuleType("basicsr.archs"))
            rrdbnet_module = types.ModuleType("basicsr.archs.rrdbnet_arch")

            class _IdentityRRDBNet:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    pass

            rrdbnet_module.RRDBNet = _IdentityRRDBNet
            sys.modules["basicsr.archs.rrdbnet_arch"] = rrdbnet_module
            setattr(basicsr_module, "archs", archs_module)
            setattr(archs_module, "rrdbnet_arch", rrdbnet_module)


def _patch_optional_texture_mesh_io() -> None:
    import importlib

    try:
        mesh_utils = importlib.import_module("DifferentiableRenderer.mesh_utils")
        mesh_render = importlib.import_module("DifferentiableRenderer.MeshRender")
        mesh_inpaint = importlib.import_module("DifferentiableRenderer.mesh_inpaint_processor")
    except Exception as exc:
        raise RuntimeError(f"Unable to import Hunyuan3D mesh IO helpers: {exc}") from exc
    mesh_render.load_mesh = mesh_utils.load_mesh
    mesh_render.save_mesh = mesh_utils.save_mesh
    mesh_render.meshVerticeInpaint = mesh_inpaint.meshVerticeInpaint


def _convert_obj_to_glb_with_trimesh(obj_path: Path, glb_path: Path) -> None:
    import trimesh

    loaded = trimesh.load(str(obj_path), force="scene")
    if hasattr(loaded, "export"):
        loaded.export(str(glb_path))
        return
    raise TypeError(f"Unable to convert textured OBJ to GLB: {type(loaded).__name__}")


class Hunyuan3DImageToMeshRuntime:
    """Lazy-loaded Hunyuan3D shape generation runtime."""

    def __init__(
        self,
        *,
        model: str,
        model_subfolder: str,
        device: str,
        torch_dtype: str,
        variant: str | None,
        paint_root: str | None,
        paint_model_subfolder: str,
        dino_ckpt_path: str | None,
        texture_max_num_view: int,
        texture_resolution: int,
        file_svc: Any,
        output_dir: str,
        warm_model: bool,
    ) -> None:
        self.model = model
        self.model_subfolder = model_subfolder
        self.device = _resolve_device(device)
        self.torch_dtype_name = torch_dtype
        self.variant = variant
        self.paint_root = paint_root
        self.paint_model_subfolder = paint_model_subfolder
        self.dino_ckpt_path = dino_ckpt_path
        self.texture_max_num_view = int(texture_max_num_view)
        self.texture_resolution = int(texture_resolution)
        self.file_svc = file_svc
        self.output_dir = Path(output_dir).expanduser()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state_lock = threading.RLock()
        self._state: dict[str, Any] = {"pipeline": None, "paint_pipeline": None}
        if warm_model:
            self._start_background_warmup()

    def _start_background_warmup(self) -> None:
        def _warm() -> None:
            try:
                logger.info("Pre-warming Hunyuan3D image-to-mesh %s on %s...", self.model, self.device)
                with self.state_lock:
                    self._ensure_pipeline()
                logger.info("Hunyuan3D image-to-mesh warm-up complete.")
            except Exception:
                logger.exception("Hunyuan3D image-to-mesh warm-up failed; first job may be cold.")

        threading.Thread(target=_warm, daemon=True, name="hunyuan3d-image2mesh-warmup").start()

    def _pretrained_args(self) -> tuple[str, dict[str, Any]]:
        kwargs: dict[str, Any] = {}
        if self.variant:
            kwargs["variant"] = self.variant
        dtype = _resolve_torch_dtype(self.torch_dtype_name, self.device)
        kwargs["torch_dtype"] = dtype
        model_path = Path(self.model).expanduser()
        target = str(model_path) if model_path.exists() else self.model
        if self.model_subfolder:
            if not model_path.exists() or (model_path / self.model_subfolder).exists():
                kwargs["subfolder"] = self.model_subfolder
        return target, kwargs

    def _ensure_pipeline(self) -> Any:
        if self._state["pipeline"] is not None:
            return self._state["pipeline"]

        Pipeline = _load_pipeline_class()
        target, kwargs = self._pretrained_args()
        logger.info("Loading Hunyuan3D image-to-mesh pipeline from %s kwargs=%s", target, kwargs)
        try:
            pipeline = Pipeline.from_pretrained(target, device=self.device, **kwargs)
        except TypeError:
            kwargs.pop("torch_dtype", None)
            pipeline = Pipeline.from_pretrained(target, **kwargs)
            if hasattr(pipeline, "to"):
                pipeline.to(self.device)
        if hasattr(pipeline, "eval"):
            pipeline.eval()
        self._state["pipeline"] = pipeline
        logger.info("Hunyuan3D image-to-mesh ready on %s", self.device)
        return pipeline

    def _model_path(self) -> Path | None:
        path = Path(self.model).expanduser()
        return path if path.exists() else None

    def _resolved_paint_root(self) -> Path | None:
        if self.paint_root:
            return Path(self.paint_root).expanduser()
        model_path = self._model_path()
        if model_path is None:
            return None
        return model_path / "hy3dpaint"

    def _resolved_dino_ckpt_path(self) -> str:
        if self.dino_ckpt_path:
            return str(Path(self.dino_ckpt_path).expanduser())
        model_path = self._model_path()
        if model_path is not None:
            for candidate in [
                model_path / "facebook--dinov2-giant",
                model_path / "dinov2-giant",
            ]:
                if candidate.exists():
                    return str(candidate)
        return "facebook/dinov2-giant"

    def _texture_dependency_status(self) -> dict[str, Any]:
        paint_root = self._resolved_paint_root()
        model_path = self._model_path()
        dino_path = self._resolved_dino_ckpt_path()
        missing: list[str] = []
        checks: dict[str, bool] = {}
        imports: dict[str, dict[str, Any]] = {}

        def _check(name: str, path: Path | None) -> None:
            ok = bool(path and path.exists())
            checks[name] = ok
            if not ok:
                missing.append(name if path is None else f"{name} ({path})")

        _check("paint_root", paint_root)
        extra_paths: list[Path] = []
        if paint_root is not None:
            _check("textureGenPipeline.py", paint_root / "textureGenPipeline.py")
            _check("cfgs/hunyuan-paint-pbr.yaml", paint_root / "cfgs" / "hunyuan-paint-pbr.yaml")
            _check("hunyuanpaintpbr", paint_root / "hunyuanpaintpbr")
            _check("custom_rasterizer", paint_root / "custom_rasterizer")
            _check(
                f"custom_rasterizer_kernel.{sys.implementation.cache_tag}.so",
                paint_root
                / "custom_rasterizer"
                / f"custom_rasterizer_kernel.{sys.implementation.cache_tag}-x86_64-linux-gnu.so",
            )
            _check("DifferentiableRenderer", paint_root / "DifferentiableRenderer")
            _check("utils/simplify_mesh_utils.py", paint_root / "utils" / "simplify_mesh_utils.py")
            _check("utils/pipeline_utils.py", paint_root / "utils" / "pipeline_utils.py")
            _check("utils/image_super_utils.py", paint_root / "utils" / "image_super_utils.py")
            _check("utils/uvwrap_utils.py", paint_root / "utils" / "uvwrap_utils.py")
            extra_paths = [paint_root, paint_root / "custom_rasterizer"]
        _check(
            self.paint_model_subfolder,
            model_path / self.paint_model_subfolder if model_path is not None else None,
        )
        dino_local_path = Path(dino_path).expanduser()
        dino_is_local = dino_local_path.is_absolute()
        dino_ready = bool(not dino_is_local or _has_local_dino_checkpoint(dino_local_path))
        dino_uses_zero_fallback = bool(dino_is_local and not dino_ready)
        checks["dino_ckpt_path"] = dino_ready

        if paint_root is not None:
            for module_name in [
                "custom_rasterizer",
                "DifferentiableRenderer.MeshRender",
            ]:
                status = _module_import_status(module_name, extra_paths)
                imports[module_name] = status
                if not status["ok"]:
                    missing.append(f"import {module_name} ({status['error']})")
        return {
            "paint_root": str(paint_root) if paint_root is not None else None,
            "paint_model_subfolder": self.paint_model_subfolder,
            "dino_ckpt_path": dino_path,
            "dino_uses_zero_fallback": dino_uses_zero_fallback,
            "texture_max_num_view": self.texture_max_num_view,
            "texture_resolution": self.texture_resolution,
            "available": not missing,
            "checks": checks,
            "imports": imports,
            "missing": missing,
            "loaded": self._state["paint_pipeline"] is not None,
            "python": {
                "version": platform.python_version(),
                "cache_tag": sys.implementation.cache_tag,
                "executable": sys.executable,
            },
        }

    def _ensure_paint_pipeline(self) -> Any:
        if self._state["paint_pipeline"] is not None:
            return self._state["paint_pipeline"]
        if not self.device.startswith("cuda"):
            raise RuntimeError("Hunyuan3D texture generation currently requires a CUDA device.")

        status = self._texture_dependency_status()
        if not status["available"]:
            raise RuntimeError(_format_missing_texture_deps(list(status["missing"])))
        paint_root = Path(str(status["paint_root"]))
        model_path = self._model_path()
        if model_path is None:
            raise RuntimeError("Texture generation requires a local Hunyuan3D model snapshot path.")

        _prepend_syspath(paint_root)
        _prepend_syspath(paint_root / "custom_rasterizer")
        import torch  # noqa: F401
        realesrgan_ckpt_path = paint_root / "ckpt" / "RealESRGAN_x4plus.pth"
        _install_optional_texture_fallbacks(realesrgan_ckpt_path=realesrgan_ckpt_path)
        _patch_optional_texture_mesh_io()
        from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

        config = Hunyuan3DPaintConfig(
            max_num_view=self.texture_max_num_view,
            resolution=self.texture_resolution,
        )
        config.device = self.device
        config.multiview_cfg_path = str(paint_root / "cfgs" / "hunyuan-paint-pbr.yaml")
        config.custom_pipeline = str(paint_root / "hunyuanpaintpbr")
        config.realesrgan_ckpt_path = str(realesrgan_ckpt_path)
        config.multiview_pretrained_path = str(model_path)
        config.dino_ckpt_path = self._resolved_dino_ckpt_path()
        dino_local_path = Path(config.dino_ckpt_path).expanduser()
        use_zero_dino_fallback = bool(
            dino_local_path.is_absolute() and not _has_local_dino_checkpoint(dino_local_path)
        )

        import diffusers
        import huggingface_hub

        original_snapshot_download = huggingface_hub.snapshot_download
        original_from_pretrained = diffusers.DiffusionPipeline.from_pretrained

        def _snapshot_download(repo_id: str, *args: Any, **kwargs: Any) -> str:
            if str(repo_id) == str(model_path):
                return str(model_path)
            return original_snapshot_download(repo_id, *args, **kwargs)

        def _from_pretrained(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("trust_remote_code", True)
            return original_from_pretrained(*args, **kwargs)

        original_dino_v2 = None
        dino_modules = None
        if use_zero_dino_fallback:
            import torch
            import hunyuanpaintpbr.unet.modules as dino_modules

            class _ZeroDinoV2(torch.nn.Module):
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    super().__init__()
                    self.register_buffer("_device_anchor", torch.zeros((), dtype=torch.float16), persistent=False)

                def forward(self, images: Any) -> Any:
                    if isinstance(images, torch.Tensor):
                        batch_size = int(images.shape[0])
                        view_count = int(images.shape[1]) if images.dim() >= 5 else 1
                    else:
                        batch_size = 1
                        view_count = 1
                    return torch.zeros(
                        (batch_size, view_count * 1370, 1536),
                        device=self._device_anchor.device,
                        dtype=self._device_anchor.dtype,
                    )

            original_dino_v2 = dino_modules.Dino_v2
            dino_modules.Dino_v2 = _ZeroDinoV2
            logger.warning(
                "DINOv2 checkpoint %s is missing; using zero DINO features for texture generation.",
                config.dino_ckpt_path,
            )

        logger.info(
            "Loading Hunyuan3D paint pipeline from paint_root=%s model=%s dino=%s zero_dino_fallback=%s",
            paint_root,
            model_path,
            config.dino_ckpt_path,
            use_zero_dino_fallback,
        )
        huggingface_hub.snapshot_download = _snapshot_download
        diffusers.DiffusionPipeline.from_pretrained = _from_pretrained
        cwd = os.getcwd()
        try:
            os.chdir(str(model_path))
            pipeline = Hunyuan3DPaintPipeline(config)
        finally:
            os.chdir(cwd)
            huggingface_hub.snapshot_download = original_snapshot_download
            diffusers.DiffusionPipeline.from_pretrained = original_from_pretrained
            if dino_modules is not None and original_dino_v2 is not None:
                dino_modules.Dino_v2 = original_dino_v2
        self._state["paint_pipeline"] = pipeline
        logger.info("Hunyuan3D paint pipeline ready on %s", self.device)
        return pipeline

    def _texture_mesh(self, *, shape_mesh_path: Path, image_path: Path, run_dir: Path) -> Path:
        paint_pipeline = self._ensure_paint_pipeline()
        textured_obj_path = run_dir / "object_textured.obj"
        try:
            result_path = paint_pipeline(
                mesh_path=str(shape_mesh_path),
                image_path=str(image_path),
                output_mesh_path=str(textured_obj_path),
                use_remesh=True,
                save_glb=False,
            )
        except TypeError as exc:
            if "target_reduction" not in str(exc):
                raise
            logger.warning(
                "Hunyuan3D paint remesh failed with trimesh API mismatch; retrying without remesh: %s",
                exc,
            )
            result_path = paint_pipeline(
                mesh_path=str(shape_mesh_path),
                image_path=str(image_path),
                output_mesh_path=str(textured_obj_path),
                use_remesh=False,
                save_glb=False,
            )
        candidates = [
            textured_obj_path.with_suffix(".glb"),
            Path(str(result_path)).with_suffix(".glb"),
            Path(str(result_path)),
        ]
        for candidate in candidates:
            if candidate.suffix.lower() == ".glb" and candidate.exists():
                return candidate

        textured_obj = textured_obj_path if textured_obj_path.exists() else Path(str(result_path))
        if textured_obj.suffix.lower() == ".obj" and textured_obj.exists():
            glb_path = textured_obj.with_suffix(".glb")
            _convert_obj_to_glb_with_trimesh(textured_obj, glb_path)
            if glb_path.exists():
                return glb_path
        raise RuntimeError(
            "Hunyuan3D paint pipeline completed but did not produce a GLB output. "
            f"Checked: {[str(path) for path in candidates]}"
        )

    def model_status(self) -> dict[str, Any]:
        model_path = Path(self.model).expanduser()
        texture_status = self._texture_dependency_status()
        return {
            "backend": "hunyuan3d:image-to-mesh",
            "model": self.model,
            "model_exists": model_path.exists(),
            "model_subfolder": self.model_subfolder,
            "device": self.device,
            "torch_dtype": self.torch_dtype_name,
            "variant": self.variant,
            "model_loaded": self._state["pipeline"] is not None,
            "paint_model_loaded": self._state["paint_pipeline"] is not None,
            "output_dir": str(self.output_dir),
            "supports_texture": texture_status["available"],
            "texture": texture_status,
        }

    def reconstruct_object(
        self,
        *,
        image_base64: str | None = None,
        image_file_id: str | None = None,
        bbox_normalized: list[float] | None = None,
        mask: list[list[float]] | None = None,
        mask_rle: str | None = None,
        seed: int | None = None,
        mesh_format: str = "glb",
        num_inference_steps: int = 30,
        guidance_scale: float = 5.5,
        octree_resolution: int = 256,
        with_texture: bool = False,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate an object mesh from an image and optional region."""
        if bool(image_base64) == bool(image_file_id):
            raise ValueError("Provide exactly one of image_base64 or image_file_id.")
        mesh_format = mesh_format.lower().lstrip(".")
        if mesh_format not in SUPPORTED_FORMATS:
            raise ValueError(f"mesh_format must be one of {sorted(SUPPORTED_FORMATS)}")
        if with_texture and mesh_format != "glb":
            raise ValueError("with_texture=true currently requires mesh_format='glb'.")
        if num_inference_steps <= 0 or octree_resolution <= 0:
            raise ValueError("num_inference_steps and octree_resolution must be positive.")

        image = _decode_image(image_base64) if image_base64 else _load_image_from_file_id(self.file_svc, image_file_id or "")
        if mask is not None:
            region_mask = _mask_from_dense(mask)
        elif mask_rle:
            region_mask = _mask_from_rle(mask_rle)
        elif bbox_normalized is not None:
            region_mask = _bbox_mask(image.size, bbox_normalized)
        else:
            region_mask = None
        cropped, region_metadata = _alpha_crop(image, region_mask)

        tag = run_id or uuid4().hex
        run_dir = self.output_dir / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        input_path = run_dir / "input.png"
        mesh_path = run_dir / ("object_shape.glb" if with_texture else f"object.{mesh_format}")
        cropped.save(input_path)

        call_kwargs: dict[str, Any] = {
            "image": cropped,
            "num_inference_steps": int(num_inference_steps),
            "guidance_scale": float(guidance_scale),
            "octree_resolution": int(octree_resolution),
        }
        if seed is not None:
            try:
                import torch

                generator_device = self.device if self.device.startswith("cuda") else "cpu"
                call_kwargs["generator"] = torch.Generator(device=generator_device).manual_seed(int(seed))
            except Exception:
                logger.exception("Failed to create torch generator; continuing without deterministic seed.")

        started_at = time.time()
        texture_duration_seconds: float | None = None
        with self.state_lock:
            pipeline = self._ensure_pipeline()
            try:
                mesh = pipeline(**call_kwargs)
            except TypeError:
                call_kwargs.pop("generator", None)
                mesh = pipeline(**call_kwargs)
        if isinstance(mesh, (list, tuple)):
            if not mesh:
                raise ValueError("Hunyuan3D returned no meshes.")
            mesh = mesh[0]
        _export_mesh(mesh, mesh_path)
        output_mesh_path = mesh_path
        if with_texture:
            texture_started_at = time.time()
            output_mesh_path = self._texture_mesh(
                shape_mesh_path=mesh_path,
                image_path=input_path,
                run_dir=run_dir,
            )
            texture_duration_seconds = time.time() - texture_started_at
        mesh_file_id = self.file_svc.save_output(output_mesh_path)

        try:
            shutil.rmtree(run_dir, ignore_errors=True)
        except Exception:
            logger.exception("Failed to clean temporary Hunyuan3D run directory %s", run_dir)

        file_entry = {
            "format": mesh_format,
            "file_id": mesh_file_id,
            "artifact_role": "surface_mesh",
            "is_primary": True,
        }
        return {
            "request_id": tag,
            "files": [file_entry],
            "outputs": [file_entry],
            "preferred_mesh": file_entry,
            "primary_mesh": file_entry,
            "mesh_file_id": mesh_file_id,
            "metadata": {
                "backend": "hunyuan3d:image-to-mesh",
                "textured": bool(with_texture),
                "image_width": image.width,
                "image_height": image.height,
                "input_width": cropped.width,
                "input_height": cropped.height,
                "seed": seed,
                "num_inference_steps": int(num_inference_steps),
                "guidance_scale": float(guidance_scale),
                "octree_resolution": int(octree_resolution),
                "duration_seconds": round(time.time() - started_at, 3),
                "texture_duration_seconds": (
                    round(texture_duration_seconds, 3)
                    if texture_duration_seconds is not None
                    else None
                ),
                **region_metadata,
            },
        }


def create_mcp_server(
    model: str = DEFAULT_MODEL,
    model_subfolder: str = DEFAULT_MODEL_SUBFOLDER,
    device: str = "cuda",
    torch_dtype: str = "auto",
    variant: str | None = None,
    paint_root: str | None = None,
    paint_model_subfolder: str = DEFAULT_PAINT_MODEL_SUBFOLDER,
    dino_ckpt_path: str | None = None,
    texture_max_num_view: int = DEFAULT_TEXTURE_MAX_NUM_VIEW,
    texture_resolution: int = DEFAULT_TEXTURE_RESOLUTION,
    output_dir: str = "/tmp/zaiwu/runs/hunyuan3d_image2mesh",
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 1000,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
    warm_model: bool = False,
) -> Any:
    """Build and return a FastMCP server for untextured Hunyuan3D generation."""
    from mcp.server.fastmcp import FastMCP
    from zaiwu.platform.observability import build_health_report
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes

    file_svc = FileService(storage_dir, max_upload_mb)
    runtime = Hunyuan3DImageToMeshRuntime(
        model=model,
        model_subfolder=model_subfolder,
        device=device,
        torch_dtype=torch_dtype,
        variant=variant,
        paint_root=paint_root,
        paint_model_subfolder=paint_model_subfolder,
        dino_ckpt_path=dino_ckpt_path,
        texture_max_num_view=texture_max_num_view,
        texture_resolution=texture_resolution,
        file_svc=file_svc,
        output_dir=output_dir,
        warm_model=warm_model,
    )

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("hunyuan3d-image2mesh", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    queue_runtime = QueuedServiceRuntime(
        service_id=SERVICE_ID,
        jobs=JobManager(state_dir=job_state_dir),
        operations={"h3d_reconstruct_object": runtime.reconstruct_object},
        job_poll_interval=job_poll_interval,
        job_lease_seconds=job_lease_seconds,
        status_provider=runtime.model_status,
    )

    @mcp.tool()
    def h3d_info() -> dict[str, Any]:
        """Return configuration and worker status for Hunyuan3D image-to-mesh."""
        return {
            **runtime.model_status(),
            "job_state_dir": job_state_dir,
            "jobs": queue_runtime.worker_status(),
        }

    @mcp.tool()
    def h3d_reconstruct_object(
        image_base64: str | None = None,
        image_file_id: str | None = None,
        bbox_normalized: list[float] | None = None,
        mask: list[list[float]] | None = None,
        mask_rle: str | None = None,
        seed: int | None = None,
        mesh_format: str = "glb",
        num_inference_steps: int = 30,
        guidance_scale: float = 5.5,
        octree_resolution: int = 256,
        with_texture: bool = False,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate an object mesh from an image and optional region."""
        return runtime.reconstruct_object(
            image_base64=image_base64,
            image_file_id=image_file_id,
            bbox_normalized=bbox_normalized,
            mask=mask,
            mask_rle=mask_rle,
            seed=seed,
            mesh_format=mesh_format,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            octree_resolution=octree_resolution,
            with_texture=with_texture,
            run_id=run_id,
        )

    @mcp.tool()
    def h3d_reconstruct_object_async(
        image_base64: str | None = None,
        image_file_id: str | None = None,
        bbox_normalized: list[float] | None = None,
        mask: list[list[float]] | None = None,
        mask_rle: str | None = None,
        seed: int | None = None,
        mesh_format: str = "glb",
        num_inference_steps: int = 30,
        guidance_scale: float = 5.5,
        octree_resolution: int = 256,
        with_texture: bool = False,
        run_id: str | None = None,
        requested_by: str = "mcp",
    ) -> dict[str, Any]:
        """Submit a queued Hunyuan3D image-to-mesh job and return a job id."""
        record = queue_runtime.enqueue_operation(
            "h3d_reconstruct_object",
            {
                "image_base64": image_base64,
                "image_file_id": image_file_id,
                "bbox_normalized": bbox_normalized,
                "mask": mask,
                "mask_rle": mask_rle,
                "seed": seed,
                "mesh_format": mesh_format,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "octree_resolution": octree_resolution,
                "with_texture": with_texture,
                "run_id": run_id,
            },
            requested_by=requested_by,
        )
        return {"job_id": record.spec.job_id, "status": record.status, "handler": record.spec.handler}

    @mcp.tool()
    def h3d_job_status(job_id: str) -> dict[str, Any]:
        """Return the persisted status for a queued Hunyuan3D image-to-mesh job."""
        return queue_runtime.get_job_status(job_id)

    if port is not None:
        from starlette.requests import Request
        from starlette.responses import JSONResponse, Response

        @mcp.custom_route("/readyz", methods=["GET"])
        async def _ready(request: Request) -> Response:
            worker_status = queue_runtime.worker_status()
            checks = [
                {"name": "file_service", "ok": file_svc.storage_dir.exists(), "storage_dir": str(file_svc.storage_dir)},
                {"name": "jobs", "ok": Path(job_state_dir).expanduser().exists(), "job_state_dir": job_state_dir},
                {"name": "worker", "ok": worker_status["worker_active"], "worker_id": worker_status["worker_id"]},
            ]
            return JSONResponse(
                build_health_report(
                    service_id=SERVICE_ID,
                    owner="team-infra",
                    checks=checks,
                    extras=worker_status,
                )
            )

    return mcp


def parse_args() -> argparse.Namespace:
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config", default=None)
    _pre_args, _ = _pre.parse_known_args()

    from zaiwu.platform.model_paths import resolve_model_setting
    from zaiwu.services.common.config import load_service_config

    _cfg = load_service_config(_pre_args.config, "hunyuan3d_image2mesh")

    parser = argparse.ArgumentParser(description="Hunyuan3D image-to-mesh MCP server.")
    parser.add_argument("--config", default=None, metavar="FILE")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Local Hunyuan3D snapshot path or HuggingFace model ID. "
            "Defaults to <models.root>/hunyuan3d_image2mesh/Hunyuan3D-2.1 if present, "
            "otherwise tencent/Hunyuan3D-2.1."
        ),
    )
    parser.add_argument(
        "--model-subfolder",
        type=str,
        default=DEFAULT_MODEL_SUBFOLDER,
        help=f"Shape model subfolder inside the model snapshot (default: {DEFAULT_MODEL_SUBFOLDER}).",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Torch device, or 'auto'.")
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "fp16", "bfloat16", "bf16", "float32", "fp32"],
    )
    parser.add_argument("--variant", type=str, default=None, help="Optional model variant, such as fp16.")
    parser.add_argument("--paint-root", type=str, default=None, help="Path to the local hy3dpaint source tree.")
    parser.add_argument(
        "--paint-model-subfolder",
        type=str,
        default=DEFAULT_PAINT_MODEL_SUBFOLDER,
        help=f"Paint model subfolder inside the Hunyuan3D snapshot (default: {DEFAULT_PAINT_MODEL_SUBFOLDER}).",
    )
    parser.add_argument(
        "--dino-ckpt-path",
        type=str,
        default=None,
        help="Local DINOv2 checkpoint directory for with_texture=true.",
    )
    parser.add_argument("--texture-max-num-view", type=int, default=DEFAULT_TEXTURE_MAX_NUM_VIEW)
    parser.add_argument("--texture-resolution", type=int, default=DEFAULT_TEXTURE_RESOLUTION)
    parser.add_argument("--output-dir", type=str, default="/tmp/zaiwu/runs/hunyuan3d_image2mesh")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--storage-dir", type=str, default="/tmp/zaiwu/files")
    parser.add_argument("--max-upload-mb", type=int, default=1000)
    parser.add_argument("--job-state-dir", type=str, default="/tmp/zaiwu/jobs")
    parser.add_argument("--job-poll-interval", type=float, default=1.0)
    parser.add_argument("--job-lease-seconds", type=float, default=30.0)
    parser.add_argument(
        "--warm-model",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pre-warm the model at startup (default: false).",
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
    args.model = resolve_model_setting("hunyuan3d_image2mesh", "model", args.model, config_path=args.config)
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp = create_mcp_server(
        model=args.model or DEFAULT_MODEL,
        model_subfolder=args.model_subfolder,
        device=args.device,
        torch_dtype=args.torch_dtype,
        variant=args.variant,
        paint_root=args.paint_root,
        paint_model_subfolder=args.paint_model_subfolder,
        dino_ckpt_path=args.dino_ckpt_path,
        texture_max_num_view=args.texture_max_num_view,
        texture_resolution=args.texture_resolution,
        output_dir=args.output_dir,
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
