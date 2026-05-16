"""
Mesh4D MCP Server.

Wraps Mesh4D (https://github.com/jzr99/Mesh4D) to provide:
  - 4D mesh reconstruction (shape + texture + deformation) from monocular video.
  - Output: textured .obj / .glb meshes, animated GIF preview, packed tar.gz.

Mesh4D integration notes
--------------------------
Entry point::

    python hy3dshape/infer.py \\
        --input-folder  <data_parent_dir>  \\
        --output-folder <output_dir>       \\
        --ckpt-path     <denoiser.ckpt>    \\
        --hunyuan-model-path <model_dir>

Input data format expected by Mesh4D's OBJVERSESModule::

    <input_folder>/          ← passed as --input-folder (dataset_path)
        input/               ← category subfolder (fixed name)
            sequence/        ← sequence subfolder (fixed name)
                0.png        ← RGBA PNG, background-removed
                1.png
                ...
                N.png

We build this structure in <work_dir>/data/ before invoking infer.py.

Output layout produced by Mesh4D::

    <output_folder>/
        input/
            sequence_*/
                textured_gen_mesh.obj
                textured_gen_mesh.glb
                deformation_preview.gif

Our post-processing::

    <work_dir>/
        mesh4d_result.tar.gz    # packed output shipped back to caller
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Frame extraction + background removal
# ---------------------------------------------------------------------------

_SEQ_CATEGORY = "input"   # fixed category subfolder name
_SEQ_NAME     = "sequence"  # fixed sequence subfolder name


def _extract_rgba_frames(
    video_path: str,
    data_parent_dir: str,
    fps: float = 6.0,
) -> tuple[int, int, int]:
    """Extract frames from video, remove background, save as RGBA PNG.

    Creates the 2-level directory structure that Mesh4D's OBJVERSESModule expects::

        <data_parent_dir>/
            input/
                sequence/
                    0.png  1.png  ...  N.png

    Requires: cv2, rembg (pip install rembg onnxruntime)

    Returns (num_frames, height, width).
    """
    import cv2
    from rembg import remove
    from PIL import Image

    seq_dir = os.path.join(data_parent_dir, _SEQ_CATEGORY, _SEQ_NAME)
    os.makedirs(seq_dir, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, round(src_fps / fps))

    count = 0
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            rgba_img = remove(pil_img)
            # Mesh4D expects simple numeric filenames: 0.png, 1.png, ...
            out_path = os.path.join(seq_dir, f"{count}.png")
            rgba_img.save(out_path)
            count += 1
        idx += 1
    cap.release()

    logger.info("Extracted %d RGBA frames (%dx%d, stride=%d) → %s",
                count, W, H, stride, seq_dir)
    return count, H, W


# ---------------------------------------------------------------------------
# Pack outputs
# ---------------------------------------------------------------------------

def _collect_outputs(output_folder: str) -> list[str]:
    """Return list of key output files (.obj, .glb, .gif) under output_folder."""
    out = []
    for root, _dirs, files in os.walk(output_folder):
        for fname in sorted(files):
            if fname.endswith((".obj", ".glb", ".gif", ".mtl", ".png")):
                out.append(os.path.join(root, fname))
    return out


def _pack_tar(src_dir: str, tar_path: str) -> None:
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(src_dir, arcname=os.path.basename(src_dir))


# ---------------------------------------------------------------------------
# Mesh4D runner
# ---------------------------------------------------------------------------

def _resolve_infer_cmd(repo_dir: str | None) -> tuple[list[str], str]:
    """Return (cmd_prefix, cwd) for invoking Mesh4D infer.py.

    Priority:
      1. pip-installed ``mesh4d-run`` console script.
      2. ``python infer.py`` run from the ``hy3dshape/`` subdirectory of the
         cloned repository (infer.py uses relative paths for configs/ckpts
         and adds ../hy3dpaint to sys.path, so it must run from hy3dshape/).
    """
    import shutil
    import sys

    _py_bin = Path(sys.executable).parent
    _cmd_in_env = _py_bin / "mesh4d-run"
    if _cmd_in_env.exists():
        return ([str(_cmd_in_env)], os.getcwd())
    if shutil.which("mesh4d-run"):
        return (["mesh4d-run"], os.getcwd())

    if repo_dir:
        repo = Path(repo_dir).expanduser().resolve()
        hy3dshape_dir = repo / "hy3dshape"
        infer_py = hy3dshape_dir / "infer.py"
        if infer_py.exists():
            # cwd = hy3dshape/ so relative paths inside infer.py work
            return (["python", "infer.py"], str(hy3dshape_dir))

    raise RuntimeError(
        "Mesh4D not found. Either:\n"
        "  • pip install mesh4d  (from rudaoshi/Mesh4D fork)\n"
        "  • pass --repo-dir pointing to the cloned Mesh4D repository"
    )


class Mesh4DRunner:
    """Subprocess runner for Mesh4D.

    Supports two invocation modes:

    1. **pip-installed** (recommended): ``mesh4d-run --input-folder ...``
    2. **repo clone** (legacy): ``python hy3dshape/infer.py ...`` run from the
       ``hy3dshape/`` subdirectory so relative paths inside the script work.
    """

    def __init__(
        self,
        repo_dir: str | None = None,
        hunyuan_model_path: str = "",
        ckpt_path: str = "",
        device: str = "cuda:0",
        timeout_sec: int = 7200,
    ) -> None:
        self._repo_dir = repo_dir
        self._hunyuan_model_path = hunyuan_model_path
        self._ckpt_path = ckpt_path          # denoiser checkpoint
        self._device = device
        self._timeout_sec = timeout_sec
        self._lock = threading.RLock()

    def run(
        self,
        data_parent_dir: str,
        output_folder: str,
    ) -> dict[str, Any]:
        """Run Mesh4D and return a dict of output paths.

        Args:
            data_parent_dir:  Parent dir with structure input/sequence/{0.png,...}.
            output_folder:    Root directory where Mesh4D writes outputs.

        Returns dict with keys:
            output_folder, result_files, return_code, stdout_tail
        """
        cmd_prefix, cwd = _resolve_infer_cmd(self._repo_dir)
        cmd = cmd_prefix + [
            "--input-folder", data_parent_dir,
            "--output-folder", output_folder,
        ]
        if self._ckpt_path:
            cmd += ["--ckpt-path", self._ckpt_path]
        if self._hunyuan_model_path:
            cmd += ["--hunyuan-model-path", self._hunyuan_model_path]
        logger.info("Launching Mesh4D: %s", " ".join(cmd))

        env = os.environ.copy()
        if self._device.startswith("cuda:"):
            gpu_idx = self._device.split(":")[-1]
            env["CUDA_VISIBLE_DEVICES"] = gpu_idx

        with self._lock:
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    cwd=cwd,
                    env=env,
                    timeout=self._timeout_sec,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"Mesh4D timed out after {self._timeout_sec}s"
                ) from exc

        if result.returncode != 0:
            tail = (result.stderr or result.stdout or "")[-3000:]
            raise RuntimeError(
                f"Mesh4D exited with code {result.returncode}.\n{tail}"
            )

        result_files = _collect_outputs(output_folder)
        logger.info("Mesh4D produced %d output files", len(result_files))

        return {
            "output_folder": output_folder,
            "result_files": result_files,
            "return_code": result.returncode,
            "stdout_tail": (result.stdout or "")[-1000:],
        }


# ---------------------------------------------------------------------------
# MCP server factory
# ---------------------------------------------------------------------------

def create_mcp_server(
    repo_dir: str | None = None,
    hunyuan_model_path: str = "",
    ckpt_path: str = "",
    device: str = "cuda:0",
    output_dir: str = "/tmp/zaiwu/runs/mesh4d",
    reconstruction_fps: float = 6.0,
    timeout_sec: int = 7200,
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 2000,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
) -> Any:
    from mcp.server.fastmcp import FastMCP
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes

    out_path = Path(output_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    file_svc = FileService(storage_dir, max_upload_mb)
    runner = Mesh4DRunner(
        repo_dir=repo_dir,
        hunyuan_model_path=hunyuan_model_path,
        ckpt_path=ckpt_path,
        device=device,
        timeout_sec=timeout_sec,
    )
    queue_runtime: QueuedServiceRuntime | None = None

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("mesh4d", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @mcp.tool()
    def mesh4d_info() -> dict[str, Any]:
        """Return configuration and status of the Mesh4D server."""
        import shutil, sys as _sys

        _py_bin = Path(_sys.executable).parent
        pip_installed = bool((_py_bin / "mesh4d-run").exists() or shutil.which("mesh4d-run"))

        repo_infer_py: Path | None = None
        if repo_dir:
            repo_infer_py = Path(repo_dir).expanduser() / "hy3dshape" / "infer.py"

        hunyuan_path = Path(hunyuan_model_path).expanduser() if hunyuan_model_path else None
        ckpt = Path(ckpt_path).expanduser() if ckpt_path else None

        payload = {
            "backend": "mesh4d:pip" if pip_installed else "mesh4d:repo",
            "pip_installed": pip_installed,
            "repo_dir": str(Path(repo_dir).expanduser()) if repo_dir else None,
            "infer_py_exists": repo_infer_py.exists() if repo_infer_py else None,
            "hunyuan_model_path": str(hunyuan_path) if hunyuan_path else None,
            "hunyuan_model_exists": hunyuan_path.exists() if hunyuan_path else False,
            "ckpt_path": str(ckpt) if ckpt else None,
            "ckpt_exists": ckpt.exists() if ckpt else False,
            "device": device,
            "reconstruction_fps": reconstruction_fps,
            "timeout_sec": timeout_sec,
            "output_dir": str(out_path),
        }
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    @mcp.tool()
    def mesh4d_reconstruct(
        video_file_id: str,
        fps: float | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Reconstruct a 4D textured mesh from a monocular video.

        Upload the input video (.mp4, .mov, .avi, etc.) via the file service,
        then pass its ``file_id`` here.

        The server will:
          1. Extract frames at ``fps`` (default: server reconstruction_fps).
          2. Remove backgrounds with rembg → RGBA PNG frames.
          3. Run Mesh4D inference (shape + texture + deformation).
          4. Pack outputs (.obj, .glb, .gif) into a tar.gz and return its file_id.

        Args:
            video_file_id:  file_id of the input video (upload first via HTTP POST /upload).
            fps:            Frame rate for extraction (default: server reconstruction_fps).
                            Lower = fewer frames = faster but lower temporal resolution.
                            Recommended: 4–8 fps for a 5–10s clip.
            run_id:         Optional tag for the output directory. Auto-generated if omitted.

        Returns:
            {
              "result_file_id":  str,    # file_id of the packed mesh4d_result.tar.gz
              "num_frames":      int,    # number of RGBA frames processed
              "result_files":    list,   # list of output file names in the archive
              "run_dir":         str,    # server-side output directory
            }
        """
        if not video_file_id:
            raise ValueError("video_file_id is required.")

        tag = run_id or str(int(time.time()))
        work_dir = str(out_path / tag)
        data_parent_dir = os.path.join(work_dir, "data")
        mesh_output_dir = os.path.join(work_dir, "mesh_output")
        os.makedirs(work_dir, exist_ok=True)

        # ---- resolve video path ----
        video_path = str(file_svc.resolve(video_file_id))

        # ---- extract RGBA frames into data/input/sequence/{0,1,...}.png ----
        target_fps = fps or reconstruction_fps
        n_frames, _H, _W = _extract_rgba_frames(video_path, data_parent_dir, fps=target_fps)
        if n_frames == 0:
            raise RuntimeError("No frames extracted from video.")

        # ---- run Mesh4D ----
        paths = runner.run(
            data_parent_dir=data_parent_dir,
            output_folder=mesh_output_dir,
        )

        # ---- pack results ----
        tar_path = os.path.join(work_dir, "mesh4d_result.tar.gz")
        _pack_tar(mesh_output_dir, tar_path)
        result_file_id = file_svc.save_output(Path(tar_path))

        return {
            "result_file_id": result_file_id,
            "num_frames": n_frames,
            "result_files": [os.path.relpath(f, mesh_output_dir) for f in paths["result_files"]],
            "run_dir": mesh_output_dir,
        }

    queue_runtime = QueuedServiceRuntime(
        service_id="services.mesh4d",
        jobs=JobManager(state_dir=job_state_dir),
        operations={"mesh4d_reconstruct": mesh4d_reconstruct},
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
    _cfg = load_service_config(_pre_args.config, "mesh4d")

    parser = argparse.ArgumentParser(description="Mesh4D MCP server.")
    parser.add_argument("--config", default=None, metavar="FILE")
    parser.add_argument(
        "--repo-dir", type=str, default="",
        help="Path to Mesh4D repository root (optional if mesh4d is pip-installed).",
    )
    parser.add_argument(
        "--hunyuan-model-path", type=str, default="",
        help="Path to Hunyuan3D-2.1 model weights directory.",
    )
    parser.add_argument(
        "--ckpt-path", type=str, default="",
        help="Path to denoiser checkpoint (.ckpt).",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="Torch device (default: cuda:0).",
    )
    parser.add_argument(
        "--output-dir", type=str, default="/tmp/zaiwu/runs/mesh4d",
    )
    parser.add_argument(
        "--reconstruction-fps", type=float, default=6.0,
        help="Default frame rate for extraction (default: 6.0).",
    )
    parser.add_argument("--timeout-sec", type=int, default=7200)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--storage-dir", type=str, default="/tmp/zaiwu/files")
    parser.add_argument("--max-upload-mb", type=int, default=2000)

    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    args.hunyuan_model_path = resolve_path_setting(
        "mesh4d",
        "hunyuan_model_path",
        args.hunyuan_model_path,
        config_path=args.config,
    ) or ""
    args.ckpt_path = resolve_path_setting("mesh4d", "ckpt_path", args.ckpt_path, config_path=args.config) or ""
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    mcp_server = create_mcp_server(
        repo_dir=args.repo_dir or None,
        hunyuan_model_path=args.hunyuan_model_path,
        ckpt_path=args.ckpt_path,
        device=args.device,
        output_dir=args.output_dir,
        reconstruction_fps=args.reconstruction_fps,
        timeout_sec=args.timeout_sec,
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
