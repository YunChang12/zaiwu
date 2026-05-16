"""
Hunyuan3D-2mini ShapeVAE MCP Server.

Wraps Tencent Hunyuan3D-2mini's ShapeVAE encoder/decoder to provide:
  - mesh -> latent encoding
  - latent -> mesh decoding
  - mesh round-trip reconstruction

Usage:
    python -m zaiwu.services.hunyuan3d_shapevae.server \\
        --model tencent/Hunyuan3D-2mini \\
        --model-subfolder hunyuan3d-vae-v2-mini-withencoder \\
        --device cuda
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    import numpy as np
except ImportError:  # Defer the hard failure until a tensor/latent tool is used.
    np = None  # type: ignore[assignment]

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)

SERVICE_ID = "services.hunyuan3d_shapevae"
DEFAULT_MODEL = "tencent/Hunyuan3D-2mini"
DEFAULT_MODEL_SUBFOLDER = "hunyuan3d-vae-v2-mini-withencoder"
SUPPORTED_MESH_FORMATS = {"glb", "obj", "ply", "stl"}


def _resolve_device(device: str) -> str:
    """Resolve 'auto' into an available torch device string."""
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
    """Map a string dtype setting to a torch dtype."""
    import torch

    normalized = (dtype or "auto").lower()
    if normalized in {"auto", ""}:
        return torch.float16 if device.startswith(("cuda", "mps")) else torch.float32
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp32", "float32", "full"}:
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {dtype}")


def _jsonable(value: Any) -> Any:
    """Convert common tensors, arrays, paths, and numpy scalars to JSON data."""
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return {
                "shape": list(value.shape),
                "dtype": str(value.dtype).replace("torch.", ""),
                "device": str(value.device),
            }
    except Exception:
        pass
    if np is not None and isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if np is not None and isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _save_latents_npz(latents: Any, output_path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    import torch

    if np is None:
        raise RuntimeError("numpy is required to save ShapeVAE latent .npz files.")
    if isinstance(latents, (tuple, list)):
        latents = latents[0]
    if hasattr(latents, "sample") and not isinstance(latents, torch.Tensor):
        latents = latents.sample()
    if not isinstance(latents, torch.Tensor):
        raise TypeError(f"ShapeVAE encode returned unsupported latent type: {type(latents).__name__}")

    cpu_latents = latents.detach().cpu()
    try:
        array = cpu_latents.numpy()
    except TypeError:
        array = cpu_latents.to(torch.float32).numpy()
    payload_metadata = {
        **metadata,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }
    np.savez_compressed(
        output_path,
        latent=array,
        metadata=np.array(json.dumps(payload_metadata, ensure_ascii=True)),
    )
    return payload_metadata


def _load_latents_file(latent_path: Path, *, device: str, dtype: Any) -> tuple[Any, dict[str, Any]]:
    import torch

    suffix = latent_path.suffix.lower()
    if suffix == ".npz":
        if np is None:
            raise RuntimeError("numpy is required to load ShapeVAE latent .npz files.")
        with np.load(latent_path, allow_pickle=False) as data:
            array = data["latent"]
            metadata_raw = str(data["metadata"].item()) if "metadata" in data else "{}"
        metadata = json.loads(metadata_raw)
        return torch.from_numpy(array).to(device=device, dtype=dtype), metadata

    if suffix in {".pt", ".pth"}:
        raw = torch.load(latent_path, map_location="cpu")
        metadata: dict[str, Any] = {}
        if isinstance(raw, dict):
            metadata = dict(raw.get("metadata") or {})
            raw = raw.get("latent", raw.get("latents", raw.get("tensor")))
        if not isinstance(raw, torch.Tensor):
            raise TypeError(f"Unsupported latent payload in {latent_path.name}")
        return raw.to(device=device, dtype=dtype), metadata

    raise ValueError("latent_file_id must refer to a .npz, .pt, or .pth file.")


def _load_shapevae_class() -> Any:
    try:
        from hy3dgen.shapegen.models.autoencoders import ShapeVAE
    except ImportError:
        try:
            from hy3dgen.shapegen.models import ShapeVAE
        except ImportError as exc:
            raise RuntimeError(
                "Hunyuan3D ShapeVAE dependencies are not installed. "
                "Install the Hunyuan3D-2 package, for example: "
                "pip install 'zaiwu[hunyuan3d-shapevae]'"
            ) from exc
    return ShapeVAE


class Hunyuan3DShapeVAERuntime:
    """Lazy-loading runtime shared by sync tools and queued jobs."""

    def __init__(
        self,
        *,
        model: str,
        model_subfolder: str,
        device: str,
        torch_dtype: str,
        use_safetensors: bool,
        variant: str | None,
        file_svc: Any,
        output_dir: str,
        warm_model: bool,
    ) -> None:
        self.model = model
        self.model_subfolder = model_subfolder
        self.device = _resolve_device(device)
        self.torch_dtype_name = torch_dtype
        self.use_safetensors = use_safetensors
        self.variant = variant
        self.file_svc = file_svc
        self.output_dir = Path(output_dir).expanduser()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state_lock = threading.RLock()
        self._state: dict[str, Any] = {"vae": None}
        if warm_model:
            self._start_background_warmup()

    def _start_background_warmup(self) -> None:
        def _warm() -> None:
            try:
                logger.info("Pre-warming Hunyuan3D ShapeVAE %s on %s...", self.model, self.device)
                with self.state_lock:
                    self._ensure_model()
                logger.info("Hunyuan3D ShapeVAE warm-up complete.")
            except Exception:
                logger.exception("Hunyuan3D ShapeVAE warm-up failed; first job may still be cold.")

        threading.Thread(target=_warm, daemon=True, name="hunyuan3d-shapevae-warmup").start()

    def _pretrained_args(self) -> tuple[str, dict[str, Any]]:
        target = self.model
        kwargs: dict[str, Any] = {"use_safetensors": self.use_safetensors}
        model_path = Path(self.model).expanduser()
        if model_path.exists():
            target = str(model_path)
            subfolder_path = model_path / self.model_subfolder if self.model_subfolder else None
            if subfolder_path is not None and subfolder_path.exists():
                kwargs["subfolder"] = self.model_subfolder
        elif self.model_subfolder:
            kwargs["subfolder"] = self.model_subfolder
        if self.variant:
            kwargs["variant"] = self.variant
        return target, kwargs

    def _ensure_model(self) -> Any:
        if self._state["vae"] is not None:
            return self._state["vae"]

        ShapeVAE = _load_shapevae_class()
        import torch

        dtype = _resolve_torch_dtype(self.torch_dtype_name, self.device)
        target, kwargs = self._pretrained_args()
        logger.info("Loading Hunyuan3D ShapeVAE from %s kwargs=%s", target, kwargs)
        vae = ShapeVAE.from_pretrained(target, device=self.device, dtype=dtype, **kwargs)
        if hasattr(vae, "eval"):
            vae.eval()
        if hasattr(vae, "to"):
            try:
                vae.to(device=self.device, dtype=dtype)
            except TypeError:
                vae.to(self.device)
        self._state["vae"] = vae
        logger.info("Hunyuan3D ShapeVAE ready on %s dtype=%s", self.device, dtype)
        return vae

    def _dtype(self) -> Any:
        return _resolve_torch_dtype(self.torch_dtype_name, self.device)

    def model_status(self) -> dict[str, Any]:
        model_path = Path(self.model).expanduser()
        return {
            "backend": "hunyuan3d-2mini:shapevae",
            "model": self.model,
            "model_exists": model_path.exists(),
            "model_subfolder": self.model_subfolder,
            "device": self.device,
            "torch_dtype": self.torch_dtype_name,
            "use_safetensors": self.use_safetensors,
            "variant": self.variant,
            "model_loaded": self._state["vae"] is not None,
            "output_dir": str(self.output_dir),
        }

    def encode_mesh(
        self,
        mesh_file_id: str,
        *,
        num_sharp_points: int = 5120,
        num_uniform_points: int = 5120,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Encode an uploaded mesh into a compressed ShapeVAE latent .npz file.

        The input mesh must be uploaded through the file service first.
        """
        if not mesh_file_id:
            raise ValueError("mesh_file_id is required.")
        if num_sharp_points <= 0 or num_uniform_points <= 0:
            raise ValueError("num_sharp_points and num_uniform_points must be positive.")

        import torch
        from hy3dgen.shapegen.surface_loaders import SharpEdgeSurfaceLoader

        mesh_path = self.file_svc.resolve(mesh_file_id)
        tag = run_id or uuid4().hex
        latent_path = self.output_dir / tag / "shapevae_latent.npz"
        latent_path.parent.mkdir(parents=True, exist_ok=True)

        with self.state_lock, torch.inference_mode():
            loader = SharpEdgeSurfaceLoader(
                num_sharp_points=int(num_sharp_points),
                num_uniform_points=int(num_uniform_points),
            )
            surface = loader(str(mesh_path)).to(self.device, dtype=self._dtype())
            latents = self._ensure_model().encode(surface)

        metadata = _save_latents_npz(
            latents,
            latent_path,
            {
                "source_mesh_file_id": mesh_file_id,
                "source_mesh_path": str(mesh_path),
                "model": self.model,
                "model_subfolder": self.model_subfolder,
                "num_sharp_points": int(num_sharp_points),
                "num_uniform_points": int(num_uniform_points),
                "encoded_at": int(time.time()),
            },
        )
        latent_file_id = self.file_svc.save_output(latent_path)
        return {
            "latent_file_id": latent_file_id,
            "latent_metadata": metadata,
        }

    def decode_latents(
        self,
        latent_file_id: str,
        *,
        mesh_format: str = "glb",
        bounds: float = 1.01,
        mc_level: float = 0.0,
        num_chunks: int = 20000,
        octree_resolution: int = 384,
        mc_algo: str = "mc",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Decode a ShapeVAE latent file into one or more mesh files."""
        if not latent_file_id:
            raise ValueError("latent_file_id is required.")
        mesh_format = mesh_format.lower().lstrip(".")
        if mesh_format not in SUPPORTED_MESH_FORMATS:
            raise ValueError(f"mesh_format must be one of {sorted(SUPPORTED_MESH_FORMATS)}")
        if num_chunks <= 0 or octree_resolution <= 0:
            raise ValueError("num_chunks and octree_resolution must be positive.")

        import torch
        from hy3dgen.shapegen.pipelines import export_to_trimesh

        latent_path = self.file_svc.resolve(latent_file_id)
        tag = run_id or uuid4().hex
        run_dir = self.output_dir / tag
        run_dir.mkdir(parents=True, exist_ok=True)

        with self.state_lock, torch.inference_mode():
            latents, metadata = _load_latents_file(latent_path, device=self.device, dtype=self._dtype())
            decoded = self._ensure_model().decode(latents)
            mesh_outputs = self._ensure_model().latents2mesh(
                decoded,
                bounds=float(bounds),
                mc_level=float(mc_level),
                num_chunks=int(num_chunks),
                octree_resolution=int(octree_resolution),
                mc_algo=mc_algo,
                enable_pbar=False,
            )
            meshes = export_to_trimesh(mesh_outputs)

        if not isinstance(meshes, (list, tuple)):
            meshes = [meshes]
        saved: list[dict[str, Any]] = []
        for index, mesh in enumerate(meshes):
            name = "shapevae_mesh" if len(meshes) == 1 else f"shapevae_mesh_{index:03d}"
            output_path = run_dir / f"{name}.{mesh_format}"
            mesh.export(str(output_path))
            saved.append(
                {
                    "format": mesh_format,
                    "file_id": self.file_svc.save_output(output_path),
                    "mesh_index": index,
                    "name": output_path.name,
                }
            )

        return {
            "files": saved,
            "latent_file_id": latent_file_id,
            "latent_metadata": _jsonable(metadata),
            "mesh_settings": {
                "bounds": bounds,
                "mc_level": mc_level,
                "num_chunks": num_chunks,
                "octree_resolution": octree_resolution,
                "mc_algo": mc_algo,
            },
        }

    def reconstruct_mesh(
        self,
        mesh_file_id: str,
        *,
        mesh_format: str = "glb",
        num_sharp_points: int = 5120,
        num_uniform_points: int = 5120,
        bounds: float = 1.01,
        mc_level: float = 0.0,
        num_chunks: int = 20000,
        octree_resolution: int = 384,
        mc_algo: str = "mc",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Run mesh -> latent -> mesh reconstruction in one operation."""
        tag = run_id or uuid4().hex
        encoded = self.encode_mesh(
            mesh_file_id,
            num_sharp_points=num_sharp_points,
            num_uniform_points=num_uniform_points,
            run_id=f"{tag}_encode",
        )
        decoded = self.decode_latents(
            encoded["latent_file_id"],
            mesh_format=mesh_format,
            bounds=bounds,
            mc_level=mc_level,
            num_chunks=num_chunks,
            octree_resolution=octree_resolution,
            mc_algo=mc_algo,
            run_id=f"{tag}_decode",
        )
        return {
            "latent_file_id": encoded["latent_file_id"],
            "latent_metadata": encoded["latent_metadata"],
            "files": decoded["files"],
            "mesh_settings": decoded["mesh_settings"],
        }


def create_mcp_server(
    model: str = DEFAULT_MODEL,
    model_subfolder: str = DEFAULT_MODEL_SUBFOLDER,
    device: str = "cuda",
    torch_dtype: str = "auto",
    use_safetensors: bool = False,
    variant: str | None = None,
    output_dir: str = "/tmp/zaiwu/runs/hunyuan3d_shapevae",
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 1000,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
    warm_model: bool = False,
) -> Any:
    """Build and return a FastMCP server for Hunyuan3D ShapeVAE."""
    from mcp.server.fastmcp import FastMCP
    from zaiwu.platform.observability import build_health_report
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes

    file_svc = FileService(storage_dir, max_upload_mb)
    runtime = Hunyuan3DShapeVAERuntime(
        model=model,
        model_subfolder=model_subfolder,
        device=device,
        torch_dtype=torch_dtype,
        use_safetensors=use_safetensors,
        variant=variant,
        file_svc=file_svc,
        output_dir=output_dir,
        warm_model=warm_model,
    )

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("hunyuan3d-shapevae", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    queue_runtime = QueuedServiceRuntime(
        service_id=SERVICE_ID,
        jobs=JobManager(state_dir=job_state_dir),
        operations={
            "h3d_shapevae_encode_mesh": runtime.encode_mesh,
            "h3d_shapevae_decode_latents": runtime.decode_latents,
            "h3d_shapevae_reconstruct_mesh": runtime.reconstruct_mesh,
        },
        job_poll_interval=job_poll_interval,
        job_lease_seconds=job_lease_seconds,
        status_provider=runtime.model_status,
    )

    @mcp.tool()
    def h3d_shapevae_info() -> dict[str, Any]:
        """Return configuration and worker status for Hunyuan3D ShapeVAE."""
        return {
            **runtime.model_status(),
            "job_state_dir": job_state_dir,
            "jobs": queue_runtime.worker_status(),
        }

    @mcp.tool()
    def h3d_shapevae_encode_mesh(
        mesh_file_id: str,
        num_sharp_points: int = 5120,
        num_uniform_points: int = 5120,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Encode an uploaded mesh into a ShapeVAE latent .npz file."""
        return runtime.encode_mesh(
            mesh_file_id,
            num_sharp_points=num_sharp_points,
            num_uniform_points=num_uniform_points,
            run_id=run_id,
        )

    @mcp.tool()
    def h3d_shapevae_decode_latents(
        latent_file_id: str,
        mesh_format: str = "glb",
        bounds: float = 1.01,
        mc_level: float = 0.0,
        num_chunks: int = 20000,
        octree_resolution: int = 384,
        mc_algo: str = "mc",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Decode a ShapeVAE latent .npz/.pt file into mesh artifacts."""
        return runtime.decode_latents(
            latent_file_id,
            mesh_format=mesh_format,
            bounds=bounds,
            mc_level=mc_level,
            num_chunks=num_chunks,
            octree_resolution=octree_resolution,
            mc_algo=mc_algo,
            run_id=run_id,
        )

    @mcp.tool()
    def h3d_shapevae_reconstruct_mesh(
        mesh_file_id: str,
        mesh_format: str = "glb",
        num_sharp_points: int = 5120,
        num_uniform_points: int = 5120,
        bounds: float = 1.01,
        mc_level: float = 0.0,
        num_chunks: int = 20000,
        octree_resolution: int = 384,
        mc_algo: str = "mc",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Encode and decode an uploaded mesh, returning reconstructed mesh files."""
        return runtime.reconstruct_mesh(
            mesh_file_id,
            mesh_format=mesh_format,
            num_sharp_points=num_sharp_points,
            num_uniform_points=num_uniform_points,
            bounds=bounds,
            mc_level=mc_level,
            num_chunks=num_chunks,
            octree_resolution=octree_resolution,
            mc_algo=mc_algo,
            run_id=run_id,
        )

    @mcp.tool()
    def h3d_shapevae_encode_mesh_async(
        mesh_file_id: str,
        num_sharp_points: int = 5120,
        num_uniform_points: int = 5120,
        run_id: str | None = None,
        requested_by: str = "mcp",
    ) -> dict[str, Any]:
        """Submit a queued ShapeVAE mesh encoding job and return a job id."""
        record = queue_runtime.enqueue_operation(
            "h3d_shapevae_encode_mesh",
            {
                "mesh_file_id": mesh_file_id,
                "num_sharp_points": num_sharp_points,
                "num_uniform_points": num_uniform_points,
                "run_id": run_id,
            },
            requested_by=requested_by,
        )
        return {"job_id": record.spec.job_id, "status": record.status, "handler": record.spec.handler}

    @mcp.tool()
    def h3d_shapevae_decode_latents_async(
        latent_file_id: str,
        mesh_format: str = "glb",
        bounds: float = 1.01,
        mc_level: float = 0.0,
        num_chunks: int = 20000,
        octree_resolution: int = 384,
        mc_algo: str = "mc",
        run_id: str | None = None,
        requested_by: str = "mcp",
    ) -> dict[str, Any]:
        """Submit a queued ShapeVAE latent decoding job and return a job id."""
        record = queue_runtime.enqueue_operation(
            "h3d_shapevae_decode_latents",
            {
                "latent_file_id": latent_file_id,
                "mesh_format": mesh_format,
                "bounds": bounds,
                "mc_level": mc_level,
                "num_chunks": num_chunks,
                "octree_resolution": octree_resolution,
                "mc_algo": mc_algo,
                "run_id": run_id,
            },
            requested_by=requested_by,
        )
        return {"job_id": record.spec.job_id, "status": record.status, "handler": record.spec.handler}

    @mcp.tool()
    def h3d_shapevae_reconstruct_mesh_async(
        mesh_file_id: str,
        mesh_format: str = "glb",
        num_sharp_points: int = 5120,
        num_uniform_points: int = 5120,
        bounds: float = 1.01,
        mc_level: float = 0.0,
        num_chunks: int = 20000,
        octree_resolution: int = 384,
        mc_algo: str = "mc",
        run_id: str | None = None,
        requested_by: str = "mcp",
    ) -> dict[str, Any]:
        """Submit a queued ShapeVAE mesh reconstruction job and return a job id."""
        record = queue_runtime.enqueue_operation(
            "h3d_shapevae_reconstruct_mesh",
            {
                "mesh_file_id": mesh_file_id,
                "mesh_format": mesh_format,
                "num_sharp_points": num_sharp_points,
                "num_uniform_points": num_uniform_points,
                "bounds": bounds,
                "mc_level": mc_level,
                "num_chunks": num_chunks,
                "octree_resolution": octree_resolution,
                "mc_algo": mc_algo,
                "run_id": run_id,
            },
            requested_by=requested_by,
        )
        return {"job_id": record.spec.job_id, "status": record.status, "handler": record.spec.handler}

    @mcp.tool()
    def h3d_shapevae_job_status(job_id: str) -> dict[str, Any]:
        """Return the persisted status for a queued Hunyuan3D ShapeVAE job."""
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

    _cfg = load_service_config(_pre_args.config, "hunyuan3d_shapevae")

    parser = argparse.ArgumentParser(description="Hunyuan3D-2mini ShapeVAE MCP server.")
    parser.add_argument("--config", default=None, metavar="FILE")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Local Hunyuan3D-2mini snapshot path or HuggingFace model ID. "
            "Defaults to <models.root>/hunyuan3d_shapevae/Hunyuan3D-2mini if present, "
            "otherwise tencent/Hunyuan3D-2mini."
        ),
    )
    parser.add_argument(
        "--model-subfolder",
        type=str,
        default=DEFAULT_MODEL_SUBFOLDER,
        help=f"ShapeVAE subfolder inside the model snapshot (default: {DEFAULT_MODEL_SUBFOLDER}).",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Torch device, or 'auto'.")
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "fp16", "bfloat16", "bf16", "float32", "fp32"],
    )
    parser.add_argument(
        "--use-safetensors",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pass use_safetensors to ShapeVAE.from_pretrained (default: false).",
    )
    parser.add_argument("--variant", type=str, default=None, help="Optional model variant, such as fp16.")
    parser.add_argument("--output-dir", type=str, default="/tmp/zaiwu/runs/hunyuan3d_shapevae")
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
        help="Pre-warm the ShapeVAE model at startup (default: false).",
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
    args.model = resolve_model_setting("hunyuan3d_shapevae", "model", args.model, config_path=args.config)
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp = create_mcp_server(
        model=args.model or DEFAULT_MODEL,
        model_subfolder=args.model_subfolder,
        device=args.device,
        torch_dtype=args.torch_dtype,
        use_safetensors=args.use_safetensors,
        variant=args.variant,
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
