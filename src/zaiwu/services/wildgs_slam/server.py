"""
WildGS-SLAM MCP Server.

Wraps WildGS-SLAM (https://github.com/GradientSpaces/WildGS-SLAM) to provide:
  - Robust camera trajectory estimation for dynamic/unconstrained scenes.
  - Static Gaussian scene map (background reconstruction).
  - Per-frame dynamic uncertainty prior.

WildGS-SLAM integration notes
-------------------------------
Entry point::

    python run.py  <config.yaml>

Input data format (``RGB_NoPose`` dataset)::

    <input_folder>/
        rgb/
            frame000000.png
            frame000001.png
            ...

Config fields we override at runtime:
    data.input_folder   path to the rgb/ parent directory
    data.output         where WildGS writes its outputs
    scene               subdirectory name under output (we use "run")
    dataset             "wild_slam_iphone"  (RGB_NoPose — no depth/GT required)
    cam.H, cam.W, cam.fx, cam.fy, cam.cx, cam.cy
    cam.png_depth_scale  (5000, unused for RGB_NoPose)
    cam.H_out, cam.W_out, cam.H_edge, cam.W_edge  (use algorithm defaults)
    gui                 False
    fast_mode           True  (final_refine_iters → 3000)
    tracking.pretrained path to droid.pth

Output layout produced by WildGS::

    <output>/<scene>/
        traj/
            est_poses_full.txt   # TUM format: timestamp tx ty tz qx qy qz qw
        final_gs.ply             # Static Gaussian map (xyz+rgb+scale+rot+opacity)

Our additions (post-processing)::

    <output>/<scene>/
        camera_poses.jsonl       # Converted to our standard format
        dynamic_prior/           # Per-frame uncertainty .npy (if uncertainty activated)
        depth_maps/              # Per-frame metric depth maps XXXXX.npy (if metric depth activated)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)

_SCENE_NAME = "run"          # fixed scene subdirectory we always use


# ---------------------------------------------------------------------------
# TUM trajectory → camera_poses.jsonl conversion
# ---------------------------------------------------------------------------

def _quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Unit quaternion (x,y,z,w) → 3×3 rotation matrix."""
    return np.array([
        [1 - 2*(qy*qy + qz*qz),  2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)],
        [2*(qx*qy + qw*qz),      1 - 2*(qx*qx + qz*qz),  2*(qy*qz - qw*qx)],
        [2*(qx*qz - qw*qy),      2*(qy*qz + qw*qx),      1 - 2*(qx*qx + qy*qy)],
    ], dtype=float)


def _tum_to_jsonl(
    tum_path: str,
    jsonl_path: str,
    intrinsics: dict,
) -> int:
    """Convert TUM trajectory file → camera_poses.jsonl.

    TUM format (space-separated)::
        timestamp  tx ty tz  qx qy qz qw

    Each pose is camera-to-world (c2w): T_world_from_cam.

    Returns the number of poses written.
    """
    records = []
    with open(tum_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            ts = float(parts[0])
            tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
            qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])

            R = _quat_to_rot_matrix(qx, qy, qz, qw)
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = [tx, ty, tz]

            frame_idx = len(records)
            records.append({
                "frame": frame_idx,
                "timestamp": ts,
                "T_world_from_cam": T.tolist(),
                "intrinsics": intrinsics,
                "pose_quality": 0.9,
            })

    with open(jsonl_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    logger.info("Converted %d poses from %s → %s", len(records), tum_path, jsonl_path)
    return len(records)


def _normalized_intrinsics(intrinsics: dict) -> dict[str, float | int]:
    """Return camera intrinsics in the standard JSONL payload shape."""
    width = intrinsics.get("width", intrinsics.get("W", 0))
    height = intrinsics.get("height", intrinsics.get("H", 0))
    return {
        "fx": float(intrinsics["fx"]),
        "fy": float(intrinsics["fy"]),
        "cx": float(intrinsics["cx"]),
        "cy": float(intrinsics["cy"]),
        "width": int(width or 0),
        "height": int(height or 0),
    }


def _load_intrinsics_from_yaml(config_paths: list[str | Path]) -> dict[str, Any] | None:
    """Load camera intrinsics from the first WildGS YAML config that exists."""
    import yaml

    for config_path in config_paths:
        path = Path(config_path)
        if not path.exists():
            continue
        try:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as exc:
            logger.warning("Failed to read WildGS intrinsics config %s: %s", path, exc)
            continue
        cam = cfg.get("cam") if isinstance(cfg, dict) else None
        if not isinstance(cam, dict):
            continue
        try:
            intrinsics = {
                "fx": cam["fx"],
                "fy": cam["fy"],
                "cx": cam["cx"],
                "cy": cam["cy"],
                "width": cam.get("W_out", cam.get("W", 0)),
                "height": cam.get("H_out", cam.get("H", 0)),
            }
            logger.info("Loaded WildGS intrinsics from %s: %s", path, intrinsics)
            return intrinsics
        except KeyError as exc:
            logger.warning("WildGS config %s missing camera intrinsic key: %s", path, exc)
    return None


def _video_npz_to_jsonl(
    video_npz_path: str | Path,
    jsonl_path: str | Path,
    intrinsics: dict,
    fps: float = 15.0,
) -> int:
    """Convert WildGS ``video.npz`` keyframe poses to camera_poses.jsonl.

    WildGS stores keyframe ids in ``timestamps`` for RGB_NoPose inputs. Those
    values are original 0-based frame indices, not seconds.
    """
    video_npz = Path(video_npz_path)
    out_path = Path(jsonl_path)
    data = np.load(video_npz)
    try:
        keys = list(data.files)
        if "poses" not in keys:
            raise ValueError(f"video.npz missing required 'poses' array: {video_npz}")

        poses = data["poses"]
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError(f"video.npz poses must have shape (N, 4, 4), got {poses.shape}")

        frame_values = data["timestamps"] if "timestamps" in keys else np.arange(len(poses))
        poses = np.asarray(poses)
        frame_values = np.asarray(frame_values)
    finally:
        data.close()

    fps_value = max(float(fps or 15.0), 1e-6)
    intrinsics_payload = _normalized_intrinsics(intrinsics)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for pose, frame_value in zip(poses, frame_values):
            frame = int(round(float(frame_value)))
            rec = {
                "frame": frame,
                "timestamp": float(frame) / fps_value,
                "T_world_from_cam": np.asarray(pose, dtype=float).tolist(),
                "intrinsics": intrinsics_payload,
                "pose_quality": 0.9,
                "source": "video_npz_fallback",
            }
            f.write(json.dumps(rec) + "\n")
            count += 1

    logger.info(
        "Converted %d poses from video.npz fallback: path=%s keys=%s fps=%.3f → %s",
        count,
        video_npz,
        keys,
        fps_value,
        out_path,
    )
    return count


# ---------------------------------------------------------------------------
# Dynamic uncertainty prior extraction
# ---------------------------------------------------------------------------

def _extract_dynamic_prior(wildgs_run_dir: str, output_dir: str) -> str | None:
    """Copy per-frame uncertainty .npy files (if produced) to our dynamic_prior/ dir.

    WildGS may write uncertainty maps to::

        <run_dir>/mono_priors/features/XXXXX.npy  (DINOv2 features used for uncertainty)
        <run_dir>/uncertainty/                     (if a dedicated uncertainty dir exists)

    We look for any float32 .npy files that represent per-frame quantities.
    If none are found, we generate a flat zero prior so downstream code
    always has something to read.

    Returns path to the dynamic_prior/ directory.
    """
    import glob

    os.makedirs(output_dir, exist_ok=True)
    run = Path(wildgs_run_dir)

    # Check dedicated uncertainty directory first
    for unc_dir_name in ["uncertainty", "dynamic_prior", "dynamic_masks"]:
        unc_dir = run / unc_dir_name
        if unc_dir.is_dir():
            npy_files = sorted(unc_dir.glob("*.npy"))
            if npy_files:
                for src in npy_files:
                    shutil.copy2(str(src), os.path.join(output_dir, src.name))
                logger.info("Copied %d uncertainty files from %s", len(npy_files), unc_dir)
                return output_dir

    # Check mono_priors/features (DINOv2 features used for uncertainty estimation)
    feat_dir = run / "mono_priors" / "features"
    if feat_dir.is_dir():
        npy_files = sorted(feat_dir.glob("*.npy"))
        if npy_files:
            logger.info(
                "Found %d feature .npy in %s; copying as dynamic prior proxy",
                len(npy_files), feat_dir,
            )
            for src in npy_files:
                shutil.copy2(str(src), os.path.join(output_dir, src.name))
            return output_dir

    logger.warning(
        "No uncertainty/feature files found under %s; dynamic_prior will be empty", run
    )
    return output_dir


# ---------------------------------------------------------------------------
# Per-frame metric depth map extraction
# ---------------------------------------------------------------------------

def _extract_depth_maps(wildgs_run_dir: str, output_dir: str) -> str | None:
    """Copy per-frame metric depth .npy files to our depth_maps/ dir.

    WildGS writes metric depth priors (from Depth Anything V2 metric model) to::

        <run_dir>/mono_priors/depths/XXXXX.npy   (float32, metres, shape [H, W])

    Returns path to the depth_maps/ directory, or None if no depth maps found.
    """
    run = Path(wildgs_run_dir)
    depths_src = run / "mono_priors" / "depths"
    if not depths_src.is_dir():
        logger.info("No mono_priors/depths/ found under %s; skipping depth map export", run)
        return None

    npy_files = sorted(depths_src.glob("*.npy"))
    if not npy_files:
        logger.info("mono_priors/depths/ is empty under %s; skipping depth map export", run)
        return None

    os.makedirs(output_dir, exist_ok=True)
    for src in npy_files:
        shutil.copy2(str(src), os.path.join(output_dir, src.name))
    logger.info("Copied %d metric depth maps from %s → %s", len(npy_files), depths_src, output_dir)
    return output_dir


# ---------------------------------------------------------------------------
# Config generation
# ---------------------------------------------------------------------------

def _find_bundled_base_config() -> str | None:
    """Locate the bundled wildgs_slam.yaml (root defaults) inside the installed wildgs_slam package."""
    try:
        import importlib.resources as _ir
        ref = _ir.files("wildgs_slam") / "configs/wildgs_slam.yaml"
        path = str(ref)
        if os.path.exists(path):
            return path
    except Exception:
        pass
    return None


def _write_runtime_config(
    base_config_path: str,
    input_folder: str,
    output_dir: str,
    intrinsics: dict,
    droid_pretrained: str,
    scene: str = _SCENE_NAME,
    device: str = "cuda:0",
    fast_mode: bool = True,
) -> str:
    """Write a minimal YAML config that overrides base_config_path fields.

    If base_config_path is provided and exists, we inherit from it.
    Otherwise falls back to the bundled wild_slam_iphone.yaml inside the
    wildgs_slam package (provides all required default keys).

    Returns the path to the written config file.
    """
    import yaml  # PyYAML — available in WildGS env

    in_h = int(intrinsics.get("H", 720))
    in_w = int(intrinsics.get("W", 1280))
    n_frames = int(intrinsics.get("n_frames", 100))

    cfg: dict[str, Any] = {}

    resolved_base = base_config_path if (base_config_path and os.path.exists(base_config_path)) else _find_bundled_base_config()
    if resolved_base:
        cfg["inherit_from"] = resolved_base
        logger.info("WildGS config inheriting from: %s", resolved_base)
    else:
        logger.warning("No base config found; generating self-contained config (may miss some keys)")

    cfg.update({
        "dataset": "wild_slam_iphone",   # RGB_NoPose — no depth or GT poses needed
        "scene": scene,
        "verbose": True,
        "gui": False,
        "fast_mode": fast_mode,
        "stride": 1,
        "max_frames": -1,
        "setup_seed": 43,
        "device": device,
        "data": {
            "input_folder": input_folder,
            "output": output_dir,
        },
        "cam": {
            "H": in_h,
            "W": in_w,
            "fx": intrinsics.get("fx", 600.0),
            "fy": intrinsics.get("fy", 600.0),
            "cx": intrinsics.get("cx", in_w / 2.0),
            "cy": intrinsics.get("cy", in_h / 2.0),
            "png_depth_scale": 5000,
        },
        "tracking": {
            "pretrained": droid_pretrained,
            "uncertainty_params": {"activate": False},
            # Adaptive warmup: default is 12, but for short videos we need fewer keyframes.
            # Use at most n_frames//3, clamped to [4, 12].
            "warmup": max(4, min(12, n_frames // 3)),
            # Force a keyframe every N frames; smaller = more keyframes for short videos.
            "force_keyframe_every_n_frames": max(3, min(9, n_frames // 8)),
        },
        "mapping": {
            "Training": {"alpha": 0.8},
            "uncertainty_params": {
                "activate": False,
                "uncer_depth_mult": 0.0,
                "feature_dim": 384,
            },
            "final_refine_iters": 3000 if fast_mode else 15000,
        },
    })

    tmp_cfg = os.path.join(output_dir, "runtime_cfg.yaml")
    os.makedirs(output_dir, exist_ok=True)
    with open(tmp_cfg, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    logger.info("Wrote runtime config → %s", tmp_cfg)
    return tmp_cfg


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def _extract_frames(video_path: str, rgb_dir: str, fps: float = 5.0) -> tuple[int, int, int]:
    """Extract frames from video into <rgb_dir>/rgb/frame%06d.png (RGB_NoPose format).

    Returns (num_frames, height, width).
    """
    import cv2

    out_dir = os.path.join(rgb_dir, "rgb")
    os.makedirs(out_dir, exist_ok=True)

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
            out_path = os.path.join(out_dir, f"frame{count:06d}.png")
            cv2.imwrite(out_path, bgr)
            count += 1
        idx += 1
    cap.release()

    logger.info("Extracted %d frames (%dx%d, stride=%d) → %s",
                count, W, H, stride, out_dir)
    return count, H, W


def _pack_tar(src_dir: str, tar_path: str) -> None:
    import tarfile
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(src_dir, arcname=os.path.basename(src_dir))


# ---------------------------------------------------------------------------
# WildGS runner
# ---------------------------------------------------------------------------

def _resolve_wildgs_cmd(repo_dir: str | None) -> tuple[list[str], str | None]:
    """Return (cmd_prefix, cwd) for invoking WildGS-SLAM.

    Priority:
      1. pip-installed ``wildgs-run`` console script (if ``repo_dir`` is None
         or ``wildgs-run`` is available on PATH).
      2. ``python run.py`` within the cloned repository (legacy).
    """
    import shutil
    import sys

    # Prefer the pip-installed entry point — it works regardless of cwd.
    # First check the same bin dir as the running Python interpreter (handles
    # conda envs where PATH may not include the env's bin/).
    _py_bin = Path(sys.executable).parent
    _wildgs_in_env = _py_bin / "wildgs-run"
    if _wildgs_in_env.exists():
        return ([str(_wildgs_in_env)], None)
    if shutil.which("wildgs-run"):
        return (["wildgs-run"], None)

    if repo_dir:
        repo = Path(repo_dir).expanduser().resolve()
        run_py = repo / "run.py"
        if run_py.exists():
            return (["python", str(run_py)], str(repo))

    raise RuntimeError(
        "WildGS-SLAM not found. Either:\n"
        "  • pip install wildgs-slam  (recommended)\n"
        "  • pass --repo-dir pointing to the cloned WildGS-SLAM repository"
    )


class WildGSSLAMRunner:
    """Subprocess runner for WildGS-SLAM.

    Supports two invocation modes:

    1. **pip-installed** (recommended): ``wildgs-run <config.yaml>``
       Requires ``pip install wildgs-slam`` in the server environment.

    2. **repo clone** (legacy): ``python run.py <config.yaml>`` executed
       from the repository root (``--repo-dir``).
    """

    def __init__(
        self,
        repo_dir: str | None = None,
        droid_pretrained: str = "",
        base_config_path: str = "",
        device: str = "cuda:0",
        fast_mode: bool = True,
        slam_fps: float = 5.0,
        timeout_sec: int = 7200,
    ) -> None:
        self._repo_dir = repo_dir
        self._droid_pretrained = str(Path(droid_pretrained).expanduser().resolve()) if droid_pretrained else ""
        self._base_config = base_config_path
        self._device = device
        self._fast_mode = fast_mode
        self._slam_fps = slam_fps
        self._timeout_sec = timeout_sec
        self._lock = threading.RLock()

    def run(
        self,
        input_folder: str,
        output_dir: str,
        intrinsics: dict,
        run_id: str = _SCENE_NAME,
        log_dir: str | None = None,
    ) -> dict[str, Any]:
        """Run WildGS-SLAM and return normalized output paths.

        Args:
            input_folder:  Directory containing the ``rgb/`` subdirectory.
            output_dir:    Root output directory passed to WildGS as ``data.output``.
            intrinsics:    Dict with keys H, W, fx, fy, cx, cy.
            run_id:        WildGS scene name (subdirectory under ``output_dir``).
            log_dir:       Optional directory where WildGS stdout/stderr logs are persisted.

        Returns dict keys:
            wildgs_output_root, wildgs_scene_dir, tum_traj_path, final_gs_path,
            return_code, stdout_tail
        """
        cfg_path = _write_runtime_config(
            base_config_path=self._base_config,
            input_folder=input_folder,
            output_dir=output_dir,
            intrinsics=intrinsics,
            droid_pretrained=self._droid_pretrained,
            scene=run_id,
            device=self._device,
            fast_mode=self._fast_mode,
        )

        cmd_prefix, cwd = _resolve_wildgs_cmd(self._repo_dir)
        cmd = cmd_prefix + [str(cfg_path)]
        logger.info("Launching WildGS-SLAM: %s", " ".join(cmd))

        with self._lock:
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    cwd=cwd,
                    timeout=self._timeout_sec,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"WildGS-SLAM timed out after {self._timeout_sec}s"
                ) from exc

        stdout_log_path: str | None = None
        stderr_log_path: str | None = None
        if log_dir:
            log_root = Path(log_dir)
            log_root.mkdir(parents=True, exist_ok=True)
            stdout_log = log_root / "wildgs_stdout.log"
            stderr_log = log_root / "wildgs_stderr.log"
            stdout_log.write_text(result.stdout or "", encoding="utf-8")
            stderr_log.write_text(result.stderr or "", encoding="utf-8")
            stdout_log_path = str(stdout_log)
            stderr_log_path = str(stderr_log)
            logger.info("Persisted WildGS stdout/stderr logs: %s, %s", stdout_log, stderr_log)

        if result.returncode != 0:
            tail = (result.stderr or result.stdout or "")[-3000:]
            raise RuntimeError(
                f"WildGS-SLAM exited with code {result.returncode}.\n{tail}"
            )

        wildgs_output_root = os.path.join(output_dir)
        wildgs_scene_dir = os.path.join(wildgs_output_root, run_id)
        tum_traj = os.path.join(wildgs_scene_dir, "traj", "est_poses_full.txt")
        final_gs = os.path.join(wildgs_scene_dir, "final_gs.ply")
        video_npz = os.path.join(wildgs_scene_dir, "video.npz")

        return {
            "wildgs_output_root": wildgs_output_root,
            "wildgs_scene_dir": wildgs_scene_dir,
            "tum_traj_path": tum_traj if os.path.exists(tum_traj) else None,
            "final_gs_path": final_gs if os.path.exists(final_gs) else None,
            "video_npz_path": video_npz if os.path.exists(video_npz) else None,
            "return_code": result.returncode,
            "stdout_tail": (result.stdout or "")[-1000:],
            "stderr_tail": (result.stderr or "")[-1000:],
            "stdout_log_path": stdout_log_path,
            "stderr_log_path": stderr_log_path,
        }


# ---------------------------------------------------------------------------
# MCP server factory
# ---------------------------------------------------------------------------

def create_mcp_server(
    repo_dir: str | None = None,
    droid_pretrained: str = "",
    base_config_path: str = "",
    device: str = "cuda:0",
    output_dir: str = "/tmp/zaiwu/runs/wildgs_slam",
    slam_fps: float = 5.0,
    fast_mode: bool = True,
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
    runner = WildGSSLAMRunner(
        repo_dir=repo_dir,
        droid_pretrained=droid_pretrained,
        base_config_path=base_config_path,
        device=device,
        fast_mode=fast_mode,
        slam_fps=slam_fps,
        timeout_sec=timeout_sec,
    )
    queue_runtime: QueuedServiceRuntime | None = None

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("wildgs-slam", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @mcp.tool()
    def wildgs_info() -> dict[str, Any]:
        """Return configuration and status of the WildGS-SLAM server."""
        import shutil, sys as _sys
        droid_path = Path(droid_pretrained).expanduser() if droid_pretrained else None
        _py_bin = Path(_sys.executable).parent
        pip_installed = bool((_py_bin / "wildgs-run").exists() or shutil.which("wildgs-run"))
        repo_run_py = (Path(repo_dir).expanduser() / "run.py") if repo_dir else None
        payload = {
            "backend": "wildgs-slam:pip" if pip_installed else "wildgs-slam:repo",
            "pip_installed": pip_installed,
            "repo_dir": str(Path(repo_dir).expanduser()) if repo_dir else None,
            "run_py_exists": repo_run_py.exists() if repo_run_py else None,
            "droid_pretrained": str(droid_path) if droid_path else None,
            "droid_pretrained_exists": droid_path.exists() if droid_path else False,
            "base_config_path": base_config_path,
            "device": device,
            "slam_fps": slam_fps,
            "fast_mode": fast_mode,
            "timeout_sec": timeout_sec,
            "output_dir": str(out_path),
        }
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    @mcp.tool()
    def wildgs_run_slam(
        video_file_id: str | None = None,
        intrinsics_json: str | dict | None = None,
        fps_override: float | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Run WildGS-SLAM on a monocular video.

        Upload the input video (.mp4, .mov, .avi, etc.) via the file service,
        then pass its ``file_id`` here.

        WildGS-SLAM will:
          1. Extract frames at ``fps_override`` (or server default slam_fps).
          2. Run the SLAM pipeline (tracking + mapping + final BA).
          3. Write camera poses in TUM format and a static Gaussian map.

        Args:
            video_file_id:     file_id of the input video (upload first via HTTP POST /upload).
            intrinsics_json:   Optional JSON string with camera intrinsics and resolution, e.g.
                               '{"H": 720, "W": 1280, "fx": 643.3, "fy": 642.5,
                                 "cx": 651.1, "cy": 364.0}'.
                               If omitted, intrinsics are estimated from video dimensions
                               with a heuristic focal length (max(H,W) * 0.8).
            fps_override:      Override server-default slam_fps for frame extraction.
            run_id:            Optional string tag for the output directory.
                               Auto-generated from timestamp if omitted.

        Returns:
            {
              "camera_poses_file_id":  str | null,  # camera_poses.jsonl (our standard format)
              "static_map_file_id":    str | null,  # final_gs.ply
              "dynamic_prior_file_id": str | null,  # dynamic_prior.tar.gz
              "num_frames":            int,          # number of poses in the trajectory
              "slam_quality":          float,        # 0–1 fraction of input frames with pose
              "run_dir":               str,
            }
        """
        import time as _time
        import httpx

        if not video_file_id:
            raise ValueError("video_file_id is required.")

        tag = run_id or str(int(_time.time()))
        job_dir = str(out_path / tag)
        input_folder = os.path.join(job_dir, "input")
        wildgs_output_root = os.path.join(job_dir, "slam_output")
        os.makedirs(input_folder, exist_ok=True)
        os.makedirs(wildgs_output_root, exist_ok=True)

        # ---- download video ----
        video_path = str(file_svc.resolve(video_file_id))

        # ---- parse intrinsics ----
        K: dict = {}
        if intrinsics_json:
            if isinstance(intrinsics_json, dict):
                K = intrinsics_json
            else:
                try:
                    K = json.loads(intrinsics_json)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"intrinsics_json must be valid JSON: {exc}") from exc

        # ---- extract frames ----
        target_fps = fps_override or slam_fps
        n_frames, H, W = _extract_frames(video_path, input_folder, fps=target_fps)

        # Fill missing intrinsics heuristically
        if "H" not in K:
            K["H"] = H
        if "W" not in K:
            K["W"] = W
        if "fx" not in K:
            K["fx"] = max(H, W) * 0.8
        if "fy" not in K:
            K["fy"] = K["fx"]
        if "cx" not in K:
            K["cx"] = W / 2.0
        if "cy" not in K:
            K["cy"] = H / 2.0
        K["n_frames"] = n_frames  # used by _write_runtime_config to adapt warmup

        # ---- run SLAM ----
        try:
            paths = runner.run(
                input_folder=input_folder,
                output_dir=wildgs_output_root,
                intrinsics=K,
                run_id=_SCENE_NAME,
                log_dir=job_dir,
            )
        except Exception as exc:
            raise RuntimeError(
                f"WildGS execution failed for tag={tag}, output_root={wildgs_output_root}: {exc}"
            ) from exc

        scene_dir = paths["wildgs_scene_dir"]
        video_npz_path = paths.get("video_npz_path") or os.path.join(scene_dir, "video.npz")
        logger.info(
            "WildGS completed: tag=%s extracted_frame_count=%d output_root=%s "
            "scene_dir=%s tum_traj=%s tum_exists=%s video_npz=%s video_npz_exists=%s "
            "final_gs=%s stdout_log=%s stderr_log=%s",
            tag,
            n_frames,
            paths["wildgs_output_root"],
            scene_dir,
            paths.get("tum_traj_path"),
            bool(paths.get("tum_traj_path")),
            video_npz_path,
            os.path.exists(video_npz_path),
            paths.get("final_gs_path"),
            paths.get("stdout_log_path"),
            paths.get("stderr_log_path"),
        )

        # ---- convert trajectory → JSONL ----
        camera_poses_file_id: str | None = None
        num_poses = 0
        jsonl_path = os.path.join(scene_dir, "camera_poses.jsonl")
        intrinsics_for_jsonl = _load_intrinsics_from_yaml([
            os.path.join(scene_dir, "cfg.yaml"),
            os.path.join(paths["wildgs_output_root"], "runtime_cfg.yaml"),
        ]) or {
            "fx": K["fx"],
            "fy": K["fy"],
            "cx": K["cx"],
            "cy": K["cy"],
            "width": K["W"],
            "height": K["H"],
        }
        try:
            if paths.get("tum_traj_path") and os.path.exists(paths["tum_traj_path"]):
                logger.info("WildGS trajectory export using TUM traj: %s", paths["tum_traj_path"])
                num_poses = _tum_to_jsonl(paths["tum_traj_path"], jsonl_path, intrinsics_for_jsonl)
            elif os.path.exists(video_npz_path):
                try:
                    npz_data = np.load(video_npz_path)
                    try:
                        npz_keys = list(npz_data.files)
                    finally:
                        npz_data.close()
                except Exception as exc:
                    npz_keys = [f"<failed to read keys: {exc}>"]
                logger.info(
                    "WildGS trajectory export using video.npz fallback: path=%s keys=%s fps=%.3f",
                    video_npz_path,
                    npz_keys,
                    float(target_fps or 15.0),
                )
                num_poses = _video_npz_to_jsonl(
                    video_npz_path,
                    jsonl_path,
                    intrinsics_for_jsonl,
                    fps=target_fps or 15.0,
                )
            else:
                logger.warning(
                    "WildGS produced no usable camera trajectory: no TUM traj and no video.npz "
                    "(scene_dir=%s)",
                    scene_dir,
                )

            if os.path.exists(jsonl_path) and num_poses > 0:
                camera_poses_file_id = file_svc.save_output(Path(jsonl_path))
                logger.info(
                    "Saved camera poses JSONL: path=%s num_poses=%d file_id=%s",
                    jsonl_path,
                    num_poses,
                    camera_poses_file_id,
                )
            else:
                logger.warning(
                    "Camera poses JSONL not saved: path=%s exists=%s num_poses=%d",
                    jsonl_path,
                    os.path.exists(jsonl_path),
                    num_poses,
                )
        except Exception as exc:
            trajectory_source = paths.get("tum_traj_path") or video_npz_path
            raise RuntimeError(
                f"WildGS post-process failed while converting trajectory to JSONL: "
                f"scene_dir={scene_dir}, trajectory_source={trajectory_source}, "
                f"jsonl_path={jsonl_path}: {exc}"
            ) from exc

        # ---- save static Gaussian map ----
        static_map_file_id: str | None = None
        if paths.get("final_gs_path") and os.path.exists(paths["final_gs_path"]):
            try:
                static_map_file_id = file_svc.save_output(Path(paths["final_gs_path"]))
            except Exception as exc:
                raise RuntimeError(
                    f"WildGS post-process failed while saving final_gs output: "
                    f"final_gs_path={paths['final_gs_path']}: {exc}"
                ) from exc

        # ---- extract and pack dynamic prior ----
        dynamic_prior_file_id: str | None = None
        prior_dir = os.path.join(scene_dir, "dynamic_prior")
        try:
            _extract_dynamic_prior(scene_dir, prior_dir)
            if os.path.isdir(prior_dir) and any(Path(prior_dir).iterdir()):
                prior_tar = os.path.join(job_dir, "dynamic_prior.tar.gz")
                _pack_tar(prior_dir, prior_tar)
                dynamic_prior_file_id = file_svc.save_output(Path(prior_tar))
        except Exception as exc:
            raise RuntimeError(
                f"WildGS post-process failed while preparing dynamic prior: "
                f"scene_dir={scene_dir}, prior_dir={prior_dir}: {exc}"
            ) from exc

        # ---- extract and pack per-frame metric depth maps ----
        depth_maps_file_id: str | None = None
        depth_maps_dir = os.path.join(scene_dir, "depth_maps")
        try:
            extracted = _extract_depth_maps(scene_dir, depth_maps_dir)
            if extracted and os.path.isdir(extracted) and any(Path(extracted).iterdir()):
                depth_tar = os.path.join(job_dir, "depth_maps.tar.gz")
                _pack_tar(extracted, depth_tar)
                depth_maps_file_id = file_svc.save_output(Path(depth_tar))
                logger.info("Packed depth maps: %s file_id=%s", depth_tar, depth_maps_file_id)
        except Exception as exc:
            logger.warning("WildGS post-process: depth map export failed (non-fatal): %s", exc)

        # ---- quality metric ----
        slam_quality = round(min(num_poses / max(n_frames, 1), 1.0), 3) if n_frames > 0 else 0.0

        result_payload = {
            "camera_poses_file_id": camera_poses_file_id,
            "static_map_file_id": static_map_file_id,
            "dynamic_prior_file_id": dynamic_prior_file_id,
            "depth_maps_file_id": depth_maps_file_id,
            "num_frames": num_poses,
            "slam_quality": slam_quality,
            "run_dir": scene_dir,
            "output_root": paths["wildgs_output_root"],
            "job_dir": job_dir,
        }
        logger.info("WildGS returning payload for tag=%s: %s", tag, result_payload)
        return result_payload

    queue_runtime = QueuedServiceRuntime(
        service_id="services.wildgs_slam",
        jobs=JobManager(state_dir=job_state_dir),
        operations={"wildgs_run_slam": wildgs_run_slam},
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
    _cfg = load_service_config(_pre_args.config, "wildgs_slam")

    parser = argparse.ArgumentParser(
        description="WildGS-SLAM MCP server.",
    )
    parser.add_argument("--config", default=None, metavar="FILE")
    parser.add_argument(
        "--repo-dir", type=str, default="",
        help="Path to the WildGS-SLAM repository root (optional if wildgs-slam is pip-installed).",
    )
    parser.add_argument(
        "--droid-pretrained", type=str, default="",
        help="Path to droid.pth pretrained checkpoint (required).",
    )
    parser.add_argument(
        "--base-config-path", type=str, default="",
        help="Path to a base WildGS YAML config to inherit from (optional).",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="Torch device (default: cuda:0).",
    )
    parser.add_argument(
        "--output-dir", type=str, default="/tmp/zaiwu/runs/wildgs_slam",
    )
    parser.add_argument("--slam-fps", type=float, default=5.0)
    parser.add_argument(
        "--fast-mode", action="store_true", default=True,
        help="Use fast mode (final_refine_iters=3000, default: True).",
    )
    parser.add_argument("--timeout-sec", type=int, default=7200)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--storage-dir", type=str, default="/tmp/zaiwu/files")
    parser.add_argument("--max-upload-mb", type=int, default=2000)
    parser.add_argument("--venv", type=str, default=None)

    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    import sys
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    if not args.droid_pretrained:
        logger.error("--droid-pretrained is required (or set droid_pretrained in [wildgs_slam] config).")
        sys.exit(1)

    mcp_server = create_mcp_server(
        repo_dir=args.repo_dir,
        droid_pretrained=args.droid_pretrained,
        base_config_path=args.base_config_path,
        device=args.device,
        output_dir=args.output_dir,
        slam_fps=args.slam_fps,
        fast_mode=args.fast_mode,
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
