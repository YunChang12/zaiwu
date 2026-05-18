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
from collections import deque
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
import sys
from typing import Any

import numpy as np

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)

_SCENE_NAME = "run"          # fixed scene subdirectory we always use
_DEFAULT_METRIC3D_REPO_DIR = "/autodl-fs/data/models/metric3d"
_DEFAULT_METRIC3D_DEPTH_MODEL = "metric3d_vit_large"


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


def _write_pose_records_jsonl(records: list[dict[str, Any]], jsonl_path: str | Path) -> int:
    """Write pose records in the standard camera_poses.jsonl format."""
    out_path = Path(jsonl_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    return len(records)


def _tum_pose_records(tum_path: str | Path, intrinsics: dict) -> list[dict[str, Any]]:
    """Load a TUM trajectory file as standard pose records."""
    records: list[dict[str, Any]] = []
    intrinsics_payload = _normalized_intrinsics(intrinsics)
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
                "intrinsics": intrinsics_payload,
                "pose_quality": 0.9,
                "source": "wildgs",
            })
    return records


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
    records = _tum_pose_records(tum_path, intrinsics)
    count = _write_pose_records_jsonl(records, jsonl_path)
    logger.info("Converted %d poses from %s → %s", count, tum_path, jsonl_path)
    return count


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


def _video_npz_pose_records(
    video_npz_path: str | Path,
    intrinsics: dict,
    fps: float = 15.0,
    source: str = "video_npz_fallback",
) -> list[dict[str, Any]]:
    """Load WildGS ``video.npz`` poses as standard pose records."""
    video_npz = Path(video_npz_path)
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
    records: list[dict[str, Any]] = []
    for pose, frame_value in zip(poses, frame_values):
        frame = int(round(float(frame_value)))
        records.append({
            "frame": frame,
            "timestamp": float(frame) / fps_value,
            "T_world_from_cam": np.asarray(pose, dtype=float).tolist(),
            "intrinsics": intrinsics_payload,
            "pose_quality": 0.9,
            "source": source,
        })
    return records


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
    records = _video_npz_pose_records(
        video_npz_path,
        intrinsics,
        fps=fps,
        source="video_npz_fallback",
    )
    count = _write_pose_records_jsonl(records, jsonl_path)
    try:
        data = np.load(video_npz_path)
        try:
            keys = list(data.files)
        finally:
            data.close()
    except Exception:
        keys = []
    logger.info(
        "Converted %d poses from video.npz fallback: path=%s keys=%s fps=%.3f → %s",
        count,
        video_npz_path,
        keys,
        max(float(fps or 15.0), 1e-6),
        jsonl_path,
    )
    return count


def _interpolate_transform(T0: np.ndarray, T1: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate camera-to-world transforms with rotation slerp when available."""
    T0 = np.asarray(T0, dtype=float)
    T1 = np.asarray(T1, dtype=float)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    out = np.eye(4, dtype=float)
    out[:3, 3] = (1.0 - alpha) * T0[:3, 3] + alpha * T1[:3, 3]
    try:
        from scipy.spatial.transform import Rotation, Slerp

        key_rots = Rotation.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]], axis=0))
        out[:3, :3] = Slerp([0.0, 1.0], key_rots)([alpha]).as_matrix()[0]
    except Exception:
        R = (1.0 - alpha) * T0[:3, :3] + alpha * T1[:3, :3]
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        out[:3, :3] = R
    return out


def _resample_pose_records(
    pose_records: list[dict[str, Any]],
    frame_count: int,
    fps: float,
    intrinsics: dict,
    pose_export_stride: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create a pose record for every requested frame.

    Missing non-keyframes are interpolated between neighbouring WildGS poses;
    leading/trailing frames use the nearest available pose and are still marked
    as interpolated so downstream consumers know they were not direct keyframes.
    """
    stride = max(1, int(pose_export_stride or 1))
    fps_value = max(float(fps or 15.0), 1e-6)
    intrinsics_payload = _normalized_intrinsics(intrinsics)
    expected_frames = list(range(0, max(int(frame_count), 0), stride))
    metadata: dict[str, Any] = {
        "pose_export_stride": stride,
        "pose_frame_count": 0,
        "failed_pose_frames": [],
        "pose_exact_frames": [],
        "pose_interpolated_frames": [],
        "pose_source": None,
    }
    if not expected_frames:
        metadata["pose_source"] = "none"
        return [], metadata
    if not pose_records:
        metadata["failed_pose_frames"] = expected_frames
        metadata["pose_source"] = "missing"
        return [], metadata

    keyed: dict[int, dict[str, Any]] = {}
    for rec in pose_records:
        try:
            keyed[int(rec["frame"])] = rec
        except Exception:
            continue
    if not keyed:
        metadata["failed_pose_frames"] = expected_frames
        metadata["pose_source"] = "missing"
        return [], metadata

    keyframes = np.array(sorted(keyed), dtype=int)
    out_records: list[dict[str, Any]] = []
    failed: list[int] = []
    exact: list[int] = []
    interpolated: list[int] = []

    for frame in expected_frames:
        try:
            if frame in keyed:
                T = np.asarray(keyed[frame]["T_world_from_cam"], dtype=float)
                source = "wildgs"
                quality = float(keyed[frame].get("pose_quality", 0.9))
                exact.append(frame)
            else:
                insert_at = int(np.searchsorted(keyframes, frame))
                if insert_at <= 0:
                    T = np.asarray(keyed[int(keyframes[0])]["T_world_from_cam"], dtype=float)
                elif insert_at >= len(keyframes):
                    T = np.asarray(keyed[int(keyframes[-1])]["T_world_from_cam"], dtype=float)
                else:
                    f0 = int(keyframes[insert_at - 1])
                    f1 = int(keyframes[insert_at])
                    alpha = (frame - f0) / max(float(f1 - f0), 1e-6)
                    T = _interpolate_transform(
                        np.asarray(keyed[f0]["T_world_from_cam"], dtype=float),
                        np.asarray(keyed[f1]["T_world_from_cam"], dtype=float),
                        alpha,
                    )
                source = "wildgs_interpolated"
                quality = 0.75
                interpolated.append(frame)

            out_records.append({
                "frame": int(frame),
                "timestamp": float(frame) / fps_value,
                "T_world_from_cam": T.tolist(),
                "intrinsics": intrinsics_payload,
                "pose_quality": quality,
                "source": source,
            })
        except Exception:
            logger.exception("Failed to resample WildGS pose for frame %d", frame)
            failed.append(int(frame))

    metadata.update({
        "pose_frame_count": len(out_records),
        "failed_pose_frames": failed,
        "pose_exact_frames": exact,
        "pose_interpolated_frames": interpolated,
        "pose_source": "wildgs" if not interpolated else "wildgs_interpolated",
    })
    return out_records, metadata


def _load_keyframe_depths(
    wildgs_run_dir: str | Path,
    video_npz_path: str | Path | None,
) -> tuple[dict[int, np.ndarray], list[str]]:
    """Load available WildGS keyframe depths indexed by frame number."""
    run = Path(wildgs_run_dir)
    sources: list[str] = []
    key_depths: dict[int, np.ndarray] = {}

    if video_npz_path and Path(video_npz_path).exists():
        data = np.load(video_npz_path)
        try:
            keys = list(data.files)
            if "depths" in keys:
                depths = np.asarray(data["depths"])
                frame_values = data["timestamps"] if "timestamps" in keys else np.arange(len(depths))
                for depth, frame_value in zip(depths, frame_values):
                    key_depths[int(round(float(frame_value)))] = np.asarray(depth)
                sources.append("video_npz:depths")
        finally:
            data.close()

    depths_src = run / "mono_priors" / "depths"
    if depths_src.is_dir():
        for src in sorted(depths_src.glob("*.npy")):
            try:
                key_depths[int(src.stem)] = np.load(src)
            except Exception:
                logger.exception("Failed to load WildGS keyframe depth %s", src)
        if any(depths_src.glob("*.npy")):
            sources.append("mono_priors/depths")

    return key_depths, sources


def _interpolate_depth_map(
    key_depths: dict[int, np.ndarray],
    keyframes: np.ndarray,
    frame: int,
) -> tuple[np.ndarray, str]:
    """Return an exact or interpolated depth map for one frame."""
    if frame in key_depths:
        return np.asarray(key_depths[frame]), "wildgs"
    insert_at = int(np.searchsorted(keyframes, frame))
    if insert_at <= 0:
        return np.asarray(key_depths[int(keyframes[0])]), "wildgs_interpolated"
    if insert_at >= len(keyframes):
        return np.asarray(key_depths[int(keyframes[-1])]), "wildgs_interpolated"
    f0 = int(keyframes[insert_at - 1])
    f1 = int(keyframes[insert_at])
    d0 = np.asarray(key_depths[f0])
    d1 = np.asarray(key_depths[f1])
    if d0.shape != d1.shape:
        raise ValueError(f"Cannot interpolate depth shapes {d0.shape} and {d1.shape}")
    alpha = (frame - f0) / max(float(f1 - f0), 1e-6)
    return (1.0 - alpha) * d0 + alpha * d1, "wildgs_interpolated"


def _expected_export_frames(frame_count: int, stride: int) -> list[int]:
    return list(range(0, max(int(frame_count), 0), max(1, int(stride or 1))))


def _validate_contiguous_depth_files(depth_dir: str | Path, expected_frames: list[int]) -> list[int]:
    base = Path(depth_dir)
    missing: list[int] = []
    for frame in expected_frames:
        path = base / f"{int(frame):05d}.npy"
        if not path.is_file():
            missing.append(int(frame))
    extra: list[int] = []
    expected_set = set(expected_frames)
    for path in base.glob("*.npy") if base.exists() else []:
        try:
            frame = int(path.stem)
        except ValueError:
            continue
        if frame not in expected_set:
            extra.append(frame)
    if extra:
        logger.warning("WildGS depth export has unexpected frame files: %s", sorted(extra))
    return missing


def _validate_pose_jsonl_frames(jsonl_path: str | Path, expected_frames: list[int]) -> tuple[int, list[int], list[int]]:
    path = Path(jsonl_path)
    if not path.exists():
        return 0, expected_frames, []
    actual_frames: list[int] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            actual_frames.append(int(rec.get("frame")))
    expected_set = set(expected_frames)
    actual_set = set(actual_frames)
    missing = [frame for frame in expected_frames if frame not in actual_set]
    unexpected = [frame for frame in actual_frames if frame not in expected_set]
    if actual_frames != expected_frames:
        logger.warning("WildGS pose JSONL frame order mismatch: expected=%s actual=%s", expected_frames[:10], actual_frames[:10])
    return len(actual_frames), missing, unexpected


def _depth_frame_indices(depth_dir: str | Path | None) -> list[int]:
    if not depth_dir:
        return []
    base = Path(depth_dir)
    if not base.exists():
        return []
    frames: list[int] = []
    for path in base.glob("*.npy"):
        try:
            frames.append(int(path.stem))
        except ValueError:
            continue
    return sorted(frames)


def _export_depth_maps_for_frames(
    wildgs_run_dir: str | Path,
    video_npz_path: str | Path | None,
    output_dir: str | Path,
    frame_count: int,
    depth_export_stride: int = 1,
) -> tuple[str | None, dict[str, Any]]:
    """Export depth_maps/XXXXX.npy for every requested frame.

    WildGS often stores metric depth only for keyframes. For explicit dense
    export requests, missing frames are filled by linear interpolation between
    neighbouring keyframe depth priors and recorded in metadata.
    """
    stride = max(1, int(depth_export_stride or 1))
    expected_frames = list(range(0, max(int(frame_count), 0), stride))
    metadata: dict[str, Any] = {
        "depth_export_stride": stride,
        "depth_frame_count": 0,
        "failed_depth_frames": [],
        "depth_exact_frames": [],
        "depth_interpolated_frames": [],
        "depth_source": None,
        "depth_unit": "meter",
    }
    if not expected_frames:
        metadata["depth_source"] = "none"
        return None, metadata

    key_depths, sources = _load_keyframe_depths(wildgs_run_dir, video_npz_path)
    metadata["depth_input_sources"] = sources
    if not key_depths:
        metadata["failed_depth_frames"] = expected_frames
        metadata["depth_source"] = "missing"
        return None, metadata

    out_dir = Path(output_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    keyframes = np.array(sorted(key_depths), dtype=int)
    failed: list[int] = []
    exact: list[int] = []
    interpolated: list[int] = []
    for frame in expected_frames:
        try:
            depth, source = _interpolate_depth_map(key_depths, keyframes, int(frame))
            if source == "wildgs":
                exact.append(int(frame))
            else:
                interpolated.append(int(frame))
            np.save(out_dir / f"{int(frame):05d}.npy", np.asarray(depth, dtype=np.float32))
        except Exception:
            logger.exception("Failed to export WildGS depth for frame %d", frame)
            failed.append(int(frame))

    depth_count = len(list(out_dir.glob("*.npy")))
    metadata.update({
        "depth_frame_count": depth_count,
        "failed_depth_frames": failed,
        "depth_exact_frames": exact,
        "depth_interpolated_frames": interpolated,
        "depth_source": "wildgs" if not interpolated else "wildgs_interpolated",
    })
    return str(out_dir), metadata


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
    dense_export: bool = False,
    metric3d_repo_dir: str = _DEFAULT_METRIC3D_REPO_DIR,
    metric3d_depth_model: str = _DEFAULT_METRIC3D_DEPTH_MODEL,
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
    keyframe_interval = 1 if dense_export else max(3, min(9, n_frames // 8))

    cfg: dict[str, Any] = {}
    resolved_metric3d_repo_dir = _normalize_metric3d_repo_dir(metric3d_repo_dir)
    resolved_metric3d_depth_model = metric3d_depth_model or _DEFAULT_METRIC3D_DEPTH_MODEL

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
            "force_keyframe_every_n_frames": keyframe_interval,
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
        "mono_prior": {
            "depth": resolved_metric3d_depth_model,
            "metric3d_repo_dir": resolved_metric3d_repo_dir,
            "metric3d_hub": resolved_metric3d_repo_dir,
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

def _extract_frames(
    video_path: str,
    rgb_dir: str,
    fps: float | None = 5.0,
    frame_stride: int | None = None,
    extract_every_input_frame: bool = False,
) -> tuple[int, int, int, dict[str, Any]]:
    """Extract frames from video into <rgb_dir>/rgb/frame%06d.png.

    Returns (slam_input_frame_count, height, width, metadata).
    """
    import cv2

    out_dir = os.path.join(rgb_dir, "rgb")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    requested_fps = float(fps) if fps is not None else None
    if extract_every_input_frame:
        stride = 1
        fps_override_used: float | None = None
        extraction_mode = "all_input_frames"
    elif frame_stride is not None:
        stride = max(1, int(frame_stride))
        fps_override_used = None
        extraction_mode = "frame_stride"
    elif requested_fps and requested_fps > 0:
        stride = max(1, round(src_fps / requested_fps))
        fps_override_used = requested_fps
        extraction_mode = "fps_override"
    else:
        stride = 1
        fps_override_used = None
        extraction_mode = "default_all_frames"
    effective_slam_fps = max(src_fps / max(stride, 1), 1e-6)

    slam_count = 0
    source_count = 0
    source_to_slam_frame_map: dict[str, int] = {}
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if source_count % stride == 0:
            out_path = os.path.join(out_dir, f"frame{slam_count:06d}.png")
            if not cv2.imwrite(out_path, bgr):
                raise RuntimeError(f"Failed to write extracted frame: {out_path}")
            source_to_slam_frame_map[str(source_count)] = slam_count
            slam_count += 1
        source_count += 1
    cap.release()

    metadata: dict[str, Any] = {
        "source_video_frame_count": source_count,
        "source_video_frame_count_reported": reported_frame_count,
        "slam_input_frame_count": slam_count,
        "extract_every_input_frame": bool(extract_every_input_frame),
        "frame_stride": stride,
        "fps_override": fps_override_used,
        "frame_index_base": 0,
        "source_to_slam_frame_map": source_to_slam_frame_map,
        "source_fps": src_fps,
        "effective_slam_fps": effective_slam_fps,
        "extraction_mode": extraction_mode,
        "source_width": W,
        "source_height": H,
    }
    logger.info(
        "[WildGS] extracted frames: count=%d source_count=%d stride=%d fps=%.6f mode=%s → %s",
        slam_count,
        source_count,
        stride,
        effective_slam_fps,
        extraction_mode,
        out_dir,
    )
    return slam_count, H, W, metadata


def _pack_tar(src_dir: str, tar_path: str) -> None:
    import tarfile
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(src_dir, arcname=os.path.basename(src_dir))


def _tail_file(path: str | Path | None, lines: int = 100) -> str:
    """Return the last N lines of a text log without failing the job."""
    if not path:
        return ""
    log_path = Path(path)
    if not log_path.exists():
        return ""
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            return "".join(deque(f, maxlen=max(1, int(lines))))
    except Exception as exc:
        return f"<failed to read {log_path}: {exc}>"


def _stderr_has_subprocess_failure(path: str | Path | None) -> str | None:
    tail = _tail_file(path, lines=160)
    if not tail:
        return None
    failure_markers = [
        "Traceback (most recent call last):",
        "torch.AcceleratorError:",
        "CUDA error:",
        "FileNotFoundError:",
        "ModuleNotFoundError:",
        "ImportError:",
    ]
    process_markers = ["Process Process-", "multiprocessing/process.py"]
    if any(marker in tail for marker in failure_markers) and any(marker in tail for marker in process_markers):
        lines = tail.splitlines()
        interesting = [line for line in lines if any(marker in line for marker in failure_markers)]
        summary = interesting[-1] if interesting else lines[-1]
        return f"WildGS subprocess stderr reported a child process failure: {summary}"
    return None


def _progress_signature(root: str | Path) -> tuple[int, int, int]:
    """Summarise file count, bytes and latest mtime under a run directory."""
    base = Path(root)
    file_count = 0
    total_size = 0
    latest_mtime_ns = 0
    if not base.exists():
        return (0, 0, 0)
    for dirpath, _, filenames in os.walk(base):
        for filename in filenames:
            path = Path(dirpath) / filename
            try:
                stat = path.stat()
            except OSError:
                continue
            file_count += 1
            total_size += int(stat.st_size)
            latest_mtime_ns = max(latest_mtime_ns, int(stat.st_mtime_ns))
    return (file_count, total_size, latest_mtime_ns)


def _terminate_process_group(proc: subprocess.Popen[Any], grace_sec: float = 20.0) -> int | None:
    """Terminate a WildGS process and its children started in a new session."""
    if proc.poll() is not None:
        return proc.returncode
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except Exception:
        logger.exception("Failed to SIGTERM WildGS process group pid=%s", proc.pid)
        try:
            proc.terminate()
        except Exception:
            logger.exception("Failed to terminate WildGS process pid=%s", proc.pid)
    try:
        return proc.wait(timeout=max(0.1, float(grace_sec)))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            logger.exception("Failed to SIGKILL WildGS process group pid=%s", proc.pid)
            try:
                proc.kill()
            except Exception:
                logger.exception("Failed to kill WildGS process pid=%s", proc.pid)
        try:
            return proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return proc.returncode


def _format_command(cmd: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def _format_wildgs_failure_context(
    *,
    reason: str,
    command: str,
    pid: int | None,
    returncode: int | None,
    runtime_cfg_path: str | Path | None,
    run_dir: str | Path | None,
    output_root: str | Path | None,
    stdout_log_path: str | Path | None,
    stderr_log_path: str | Path | None,
) -> str:
    stdout_tail = _tail_file(stdout_log_path, lines=100)
    stderr_tail = _tail_file(stderr_log_path, lines=100)
    return "\n".join([
        str(reason),
        f"command={command}",
        f"pid={pid}",
        f"returncode={returncode}",
        f"runtime_cfg_path={runtime_cfg_path}",
        f"run_dir={run_dir}",
        f"output_root={output_root}",
        f"stdout_log_path={stdout_log_path}",
        f"stderr_log_path={stderr_log_path}",
        "stdout_tail:",
        stdout_tail.rstrip() or "<empty>",
        "stderr_tail:",
        stderr_tail.rstrip() or "<empty>",
    ])


def _format_wildgs_paths_context(paths: dict[str, Any]) -> str:
    return _format_wildgs_failure_context(
        reason="WildGS subprocess context",
        command=str(paths.get("command") or ""),
        pid=paths.get("pid"),
        returncode=paths.get("return_code"),
        runtime_cfg_path=paths.get("runtime_cfg_path"),
        run_dir=paths.get("wildgs_scene_dir"),
        output_root=paths.get("wildgs_output_root"),
        stdout_log_path=paths.get("stdout_log_path"),
        stderr_log_path=paths.get("stderr_log_path"),
    )



def _tail_text(text: str | None, lines: int = 40) -> str:
    if not text:
        return ""
    return "\n".join(str(text).splitlines()[-max(1, int(lines)):])


def _normalize_metric3d_repo_dir(repo_dir: str | None) -> str:
    raw = repo_dir or _DEFAULT_METRIC3D_REPO_DIR
    return str(Path(str(raw)).expanduser())


def _metric3d_torch_home(repo_dir: str | None) -> str | None:
    if not repo_dir:
        return None
    repo = Path(repo_dir).expanduser()
    candidates = [repo]
    try:
        resolved = repo.resolve()
    except Exception:
        resolved = repo
    if resolved != repo:
        candidates.append(resolved)
    for candidate in candidates:
        if candidate.parent.name == "hub":
            return str(candidate.parent.parent)
    return None


def _metric3d_dependency_metadata(
    metric3d_repo_dir: str | None,
    metric3d_depth_model: str | None,
    droid_pretrained: str | None,
) -> dict[str, Any]:
    repo_dir = _normalize_metric3d_repo_dir(metric3d_repo_dir)
    hubconf_path = Path(repo_dir) / "hubconf.py"
    droid_path = Path(droid_pretrained).expanduser() if droid_pretrained else None
    return {
        "metric3d_repo_dir": repo_dir,
        "metric3d_hubconf_path": str(hubconf_path),
        "metric3d_hubconf_exists": hubconf_path.is_file(),
        "metric3d_depth_model": metric3d_depth_model or _DEFAULT_METRIC3D_DEPTH_MODEL,
        "metric3d_torch_home": _metric3d_torch_home(repo_dir),
        "droid_pretrained": str(droid_path) if droid_path else None,
        "droid_pretrained_exists": droid_path.is_file() if droid_path else False,
    }


def _metric3d_preflight_env(metric3d_repo_dir: str | None) -> dict[str, str]:
    env = os.environ.copy()
    repo_dir = _normalize_metric3d_repo_dir(metric3d_repo_dir)
    torch_home = _metric3d_torch_home(repo_dir)
    if torch_home:
        env["TORCH_HOME"] = torch_home
    env["METRIC3D_REPO_DIR"] = repo_dir
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _preflight_wildgs_dependencies(
    *,
    wildgs_cmd_prefix: list[str],
    wildgs_cwd: str | None,
    droid_pretrained: str,
    metric3d_repo_dir: str,
    metric3d_depth_model: str,
    metric3d_preflight_load: bool,
    metric3d_preflight_timeout_sec: int,
) -> dict[str, Any]:
    metadata = _metric3d_dependency_metadata(metric3d_repo_dir, metric3d_depth_model, droid_pretrained)
    metadata["wildgs_help_command"] = _format_command(list(wildgs_cmd_prefix) + ["--help"])
    metadata["metric3d_preflight_pretrain"] = bool(metric3d_preflight_load)
    metadata["metric3d_preflight_timeout_sec"] = int(metric3d_preflight_timeout_sec or 300)
    errors: list[str] = []

    env = _metric3d_preflight_env(metric3d_repo_dir)
    try:
        help_result = subprocess.run(
            list(wildgs_cmd_prefix) + ["--help"],
            cwd=wildgs_cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        metadata["wildgs_help_returncode"] = help_result.returncode
        metadata["wildgs_help_stdout_tail"] = _tail_text(help_result.stdout, 20)
        metadata["wildgs_help_stderr_tail"] = _tail_text(help_result.stderr, 20)
        if help_result.returncode != 0:
            errors.append(
                "WildGS CLI preflight failed: "
                f"command={metadata['wildgs_help_command']} returncode={help_result.returncode} "
                f"stderr={metadata['wildgs_help_stderr_tail']}"
            )
    except Exception as exc:
        metadata["wildgs_help_error"] = str(exc)
        errors.append(f"WildGS CLI preflight failed: {exc}")

    if not metadata["droid_pretrained_exists"]:
        errors.append(f"DROID checkpoint missing: {metadata['droid_pretrained']}")

    if not metadata["metric3d_hubconf_exists"]:
        errors.append(
            "Metric3D torch hub repo invalid: "
            f"expected hubconf.py at {metadata['metric3d_hubconf_path']}"
        )

    if metadata["metric3d_hubconf_exists"] and "metric3d_vit" in metadata["metric3d_depth_model"]:
        load_env = env.copy()
        load_env["CUDA_VISIBLE_DEVICES"] = ""
        script = "\n".join([
            "import torch",
            "from pathlib import Path",
            "repo = " + repr(metadata["metric3d_repo_dir"]),
            "depth_model = " + repr(metadata["metric3d_depth_model"]),
            "pretrain = " + repr(bool(metric3d_preflight_load)),
            "hubconf = Path(repo) / 'hubconf.py'",
            "print('repo:', repo)",
            "print('hubconf exists:', hubconf.exists())",
            "model = torch.hub.load(repo, depth_model, source='local', pretrain=pretrain)",
            "print('model_type:', type(model).__module__ + '.' + type(model).__name__)",
        ])
        try:
            load_result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=metadata["metric3d_repo_dir"],
                env=load_env,
                capture_output=True,
                text=True,
                timeout=max(10, int(metric3d_preflight_timeout_sec or 300)),
                check=False,
            )
            metadata["metric3d_preflight_returncode"] = load_result.returncode
            metadata["metric3d_preflight_stdout_tail"] = _tail_text(load_result.stdout, 40)
            metadata["metric3d_preflight_stderr_tail"] = _tail_text(load_result.stderr, 40)
            if load_result.returncode != 0:
                errors.append(
                    "Metric3D torch.hub.load preflight failed: "
                    f"repo={metadata['metric3d_repo_dir']} model={metadata['metric3d_depth_model']} "
                    f"pretrain={bool(metric3d_preflight_load)} returncode={load_result.returncode} "
                    f"stderr={metadata['metric3d_preflight_stderr_tail']}"
                )
        except Exception as exc:
            metadata["metric3d_preflight_error"] = str(exc)
            errors.append(f"Metric3D torch.hub.load preflight failed: {exc}")
    else:
        metadata["metric3d_preflight_skipped"] = True

    metadata["preflight_ok"] = not errors
    if errors:
        raise RuntimeError("\n".join(errors) + "\nmetadata=" + json.dumps(metadata, ensure_ascii=False))
    logger.info("[WildGS] preflight ok: %s", metadata)
    return metadata


def _snapshot_gpu_state() -> list[dict[str, Any]]:
    """Capture a lightweight nvidia-smi snapshot for job metadata."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=5)
    except Exception as exc:
        return [{"error": str(exc)}]
    if result.returncode != 0:
        return [{"error": (result.stderr or result.stdout or "nvidia-smi failed").strip()}]
    gpus: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "memory_total_mb": int(parts[2]),
                "memory_used_mb": int(parts[3]),
                "memory_free_mb": int(parts[4]),
                "utilization_gpu_percent": int(parts[5]),
            })
        except ValueError:
            gpus.append({"raw": line})
    return gpus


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
        timeout_sec: int = 3600,
        no_output_timeout_sec: int = 600,
        progress_check_interval_sec: float = 5.0,
        metric3d_repo_dir: str = _DEFAULT_METRIC3D_REPO_DIR,
        metric3d_depth_model: str = _DEFAULT_METRIC3D_DEPTH_MODEL,
        metric3d_preflight_load: bool = True,
        metric3d_preflight_timeout_sec: int = 300,
    ) -> None:
        self._repo_dir = repo_dir
        self._droid_pretrained = str(Path(droid_pretrained).expanduser().resolve()) if droid_pretrained else ""
        self._base_config = base_config_path
        self._device = device
        self._fast_mode = fast_mode
        self._slam_fps = slam_fps
        self._timeout_sec = max(1, int(timeout_sec or 3600))
        self._no_output_timeout_sec = max(0, int(no_output_timeout_sec or 0))
        self._progress_check_interval_sec = max(1.0, float(progress_check_interval_sec or 5.0))
        self._metric3d_repo_dir = _normalize_metric3d_repo_dir(metric3d_repo_dir)
        self._metric3d_depth_model = metric3d_depth_model or _DEFAULT_METRIC3D_DEPTH_MODEL
        self._metric3d_preflight_load = bool(metric3d_preflight_load)
        self._metric3d_preflight_timeout_sec = max(10, int(metric3d_preflight_timeout_sec or 300))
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
            dense_export=bool(intrinsics.get("dense_export", False)),
            metric3d_repo_dir=self._metric3d_repo_dir,
            metric3d_depth_model=self._metric3d_depth_model,
        )

        wildgs_output_root = os.path.join(output_dir)
        wildgs_scene_dir = os.path.join(wildgs_output_root, run_id)
        tum_traj = os.path.join(wildgs_scene_dir, "traj", "est_poses_full.txt")
        final_gs = os.path.join(wildgs_scene_dir, "final_gs.ply")
        video_npz = os.path.join(wildgs_scene_dir, "video.npz")
        log_root = Path(log_dir or output_dir)
        log_root.mkdir(parents=True, exist_ok=True)
        stdout_log = log_root / "wildgs_stdout.log"
        stderr_log = log_root / "wildgs_stderr.log"
        stdout_log_path = str(stdout_log)
        stderr_log_path = str(stderr_log)
        try:
            cmd_prefix, cwd = _resolve_wildgs_cmd(self._repo_dir)
        except Exception as exc:
            raise RuntimeError(_format_wildgs_failure_context(
                reason=f"WildGS-SLAM command could not be resolved: {exc}",
                command="<unresolved>",
                pid=None,
                returncode=None,
                runtime_cfg_path=cfg_path,
                run_dir=wildgs_scene_dir,
                output_root=wildgs_output_root,
                stdout_log_path=stdout_log_path,
                stderr_log_path=stderr_log_path,
            )) from exc
        cmd = cmd_prefix + [str(cfg_path)]
        command = _format_command(cmd)
        preflight_metadata: dict[str, Any] = {}
        try:
            preflight_metadata = _preflight_wildgs_dependencies(
                wildgs_cmd_prefix=cmd_prefix,
                wildgs_cwd=cwd,
                droid_pretrained=self._droid_pretrained,
                metric3d_repo_dir=self._metric3d_repo_dir,
                metric3d_depth_model=self._metric3d_depth_model,
                metric3d_preflight_load=self._metric3d_preflight_load,
                metric3d_preflight_timeout_sec=self._metric3d_preflight_timeout_sec,
            )
        except Exception as exc:
            raise RuntimeError(_format_wildgs_failure_context(
                reason=f"WildGS-SLAM preflight failed: {exc}",
                command=command,
                pid=None,
                returncode=None,
                runtime_cfg_path=cfg_path,
                run_dir=wildgs_scene_dir,
                output_root=wildgs_output_root,
                stdout_log_path=stdout_log_path,
                stderr_log_path=stderr_log_path,
            )) from exc
        expected_output_paths = {
            "wildgs_output_root": wildgs_output_root,
            "wildgs_scene_dir": wildgs_scene_dir,
            "tum_traj_path": tum_traj,
            "final_gs_path": final_gs,
            "video_npz_path": video_npz,
        }

        logger.info("[WildGS] runtime_cfg path: %s", cfg_path)
        logger.info("[WildGS] launching command: %s", command)
        logger.info("[WildGS] expected output paths: %s", expected_output_paths)

        proc: subprocess.Popen[Any] | None = None
        start_monotonic = time.monotonic()
        last_progress = start_monotonic
        last_check = start_monotonic
        returncode: int | None = None
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        metric3d_torch_home = _metric3d_torch_home(self._metric3d_repo_dir)
        if metric3d_torch_home:
            env["TORCH_HOME"] = metric3d_torch_home
        env["METRIC3D_REPO_DIR"] = self._metric3d_repo_dir

        with self._lock:
            with stdout_log.open("ab", buffering=0) as stdout_f, stderr_log.open("ab", buffering=0) as stderr_f:
                stdout_f.write(f"# command: {command}\n# runtime_cfg: {cfg_path}\n".encode("utf-8"))
                stderr_f.write(f"# command: {command}\n# runtime_cfg: {cfg_path}\n".encode("utf-8"))
                progress_sig = _progress_signature(log_root)
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=stdout_f,
                        stderr=stderr_f,
                        cwd=cwd,
                        env=env,
                        start_new_session=True,
                    )
                except Exception as exc:
                    raise RuntimeError(_format_wildgs_failure_context(
                        reason=f"WildGS-SLAM failed to start: {exc}",
                        command=command,
                        pid=None,
                        returncode=None,
                        runtime_cfg_path=cfg_path,
                        run_dir=wildgs_scene_dir,
                        output_root=wildgs_output_root,
                        stdout_log_path=stdout_log_path,
                        stderr_log_path=stderr_log_path,
                    )) from exc

                logger.info("[WildGS] process pid: %s", proc.pid)
                while True:
                    returncode = proc.poll()
                    if returncode is not None:
                        break

                    now = time.monotonic()
                    if self._timeout_sec and now - start_monotonic > self._timeout_sec:
                        returncode = _terminate_process_group(proc)
                        logger.info("[WildGS] process returncode: %s", returncode)
                        raise RuntimeError(_format_wildgs_failure_context(
                            reason=f"WildGS-SLAM timed out after {self._timeout_sec}s",
                            command=command,
                            pid=proc.pid,
                            returncode=returncode,
                            runtime_cfg_path=cfg_path,
                            run_dir=wildgs_scene_dir,
                            output_root=wildgs_output_root,
                            stdout_log_path=stdout_log_path,
                            stderr_log_path=stderr_log_path,
                        ))

                    if now - last_check >= self._progress_check_interval_sec:
                        current_sig = _progress_signature(log_root)
                        subprocess_failure = _stderr_has_subprocess_failure(stderr_log_path)
                        if subprocess_failure:
                            returncode = _terminate_process_group(proc)
                            logger.info("[WildGS] process returncode: %s", returncode)
                            raise RuntimeError(_format_wildgs_failure_context(
                                reason=subprocess_failure,
                                command=command,
                                pid=proc.pid,
                                returncode=returncode,
                                runtime_cfg_path=cfg_path,
                                run_dir=wildgs_scene_dir,
                                output_root=wildgs_output_root,
                                stdout_log_path=stdout_log_path,
                                stderr_log_path=stderr_log_path,
                            ))
                        if current_sig != progress_sig:
                            progress_sig = current_sig
                            last_progress = now
                        elif self._no_output_timeout_sec and now - last_progress > self._no_output_timeout_sec:
                            returncode = _terminate_process_group(proc)
                            logger.info("[WildGS] process returncode: %s", returncode)
                            raise RuntimeError(_format_wildgs_failure_context(
                                reason=(
                                    "WildGS-SLAM produced no output changes for "
                                    f"{self._no_output_timeout_sec}s"
                                ),
                                command=command,
                                pid=proc.pid,
                                returncode=returncode,
                                runtime_cfg_path=cfg_path,
                                run_dir=wildgs_scene_dir,
                                output_root=wildgs_output_root,
                                stdout_log_path=stdout_log_path,
                                stderr_log_path=stderr_log_path,
                            ))
                        last_check = now
                    time.sleep(1.0)

        logger.info("[WildGS] process returncode: %s", returncode)

        if returncode != 0:
            raise RuntimeError(_format_wildgs_failure_context(
                reason=f"WildGS-SLAM exited with code {returncode}",
                command=command,
                pid=proc.pid if proc else None,
                returncode=returncode,
                runtime_cfg_path=cfg_path,
                run_dir=wildgs_scene_dir,
                output_root=wildgs_output_root,
                stdout_log_path=stdout_log_path,
                stderr_log_path=stderr_log_path,
            ))

        return {
            "wildgs_output_root": wildgs_output_root,
            "wildgs_scene_dir": wildgs_scene_dir,
            "tum_traj_path": tum_traj if os.path.exists(tum_traj) else None,
            "final_gs_path": final_gs if os.path.exists(final_gs) else None,
            "video_npz_path": video_npz if os.path.exists(video_npz) else None,
            "return_code": returncode,
            "stdout_tail": _tail_file(stdout_log_path, lines=30),
            "stderr_tail": _tail_file(stderr_log_path, lines=30),
            "stdout_log_path": stdout_log_path,
            "stderr_log_path": stderr_log_path,
            "runtime_cfg_path": str(cfg_path),
            "command": command,
            "pid": proc.pid if proc else None,
            "expected_output_paths": expected_output_paths,
            "wildgs_run_timeout_sec": self._timeout_sec,
            "wildgs_no_output_timeout_sec": self._no_output_timeout_sec,
            "preflight_metadata": preflight_metadata,
            "metric3d_repo_dir": self._metric3d_repo_dir,
            "metric3d_depth_model": self._metric3d_depth_model,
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
    timeout_sec: int = 3600,
    wildgs_run_timeout_sec: int | None = None,
    wildgs_no_output_timeout_sec: int = 600,
    wildgs_progress_check_interval_sec: float = 5.0,
    min_free_gpu_memory_mb: int = 0,
    metric3d_repo_dir: str = _DEFAULT_METRIC3D_REPO_DIR,
    metric3d_depth_model: str = _DEFAULT_METRIC3D_DEPTH_MODEL,
    metric3d_preflight_load: bool = True,
    metric3d_preflight_timeout_sec: int = 300,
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
    effective_run_timeout_sec = int(wildgs_run_timeout_sec or timeout_sec or 3600)
    runner = WildGSSLAMRunner(
        repo_dir=repo_dir,
        droid_pretrained=droid_pretrained,
        base_config_path=base_config_path,
        device=device,
        fast_mode=fast_mode,
        slam_fps=slam_fps,
        timeout_sec=effective_run_timeout_sec,
        no_output_timeout_sec=wildgs_no_output_timeout_sec,
        progress_check_interval_sec=wildgs_progress_check_interval_sec,
        metric3d_repo_dir=metric3d_repo_dir,
        metric3d_depth_model=metric3d_depth_model,
        metric3d_preflight_load=metric3d_preflight_load,
        metric3d_preflight_timeout_sec=metric3d_preflight_timeout_sec,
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
        metric3d_meta = _metric3d_dependency_metadata(metric3d_repo_dir, metric3d_depth_model, droid_pretrained)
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
            "timeout_sec": effective_run_timeout_sec,
            "wildgs_run_timeout_sec": effective_run_timeout_sec,
            "wildgs_no_output_timeout_sec": wildgs_no_output_timeout_sec,
            "min_free_gpu_memory_mb": min_free_gpu_memory_mb,
            "metric3d_repo_dir": metric3d_meta["metric3d_repo_dir"],
            "metric3d_hubconf_path": metric3d_meta["metric3d_hubconf_path"],
            "metric3d_hubconf_exists": metric3d_meta["metric3d_hubconf_exists"],
            "metric3d_depth_model": metric3d_meta["metric3d_depth_model"],
            "metric3d_torch_home": metric3d_meta["metric3d_torch_home"],
            "metric3d_preflight_load": metric3d_preflight_load,
            "metric3d_preflight_timeout_sec": metric3d_preflight_timeout_sec,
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
        export_depth_every_frame: bool = False,
        depth_export_stride: int | None = None,
        pose_export_stride: int | None = None,
        extract_every_input_frame: bool = False,
        frame_stride: int | None = None,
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
                               Ignored when extract_every_input_frame is true or
                               frame_stride is provided.
            run_id:            Optional string tag for the output directory.
                               Auto-generated from timestamp if omitted.
            export_depth_every_frame:
                               If true, export one depth map and one pose for every
                               processed video frame.
            extract_every_input_frame:
                               If true, extract every source video frame and ignore
                               fps_override for extraction.
            frame_stride:      Optional source video frame stride. Used only when
                               extract_every_input_frame is false.
            depth_export_stride:
                               Depth export stride. Defaults to 1 when dense export
                               is requested, otherwise preserves existing behaviour.
            pose_export_stride:
                               Pose export stride. Defaults to 1 when dense export
                               is requested, otherwise preserves existing behaviour.

        Returns:
            {
              "camera_poses_file_id":  str | null,  # camera_poses.jsonl (our standard format)
              "static_map_file_id":    str | null,  # final_gs.ply
              "dynamic_prior_file_id": str | null,  # dynamic_prior.tar.gz
              "num_frames":            int,          # number of poses in the trajectory
              "slam_quality":          float,        # 0–1 fraction of input frames with pose
              "run_dir":               str,
              "metadata":              dict,         # export counts, units, failures
            }
        """
        import time as _time

        if not video_file_id:
            raise ValueError("video_file_id is required.")

        tag = run_id or str(int(_time.time()))
        job_dir = str(out_path / tag)
        input_folder = os.path.join(job_dir, "input")
        wildgs_output_root = os.path.join(job_dir, "slam_output")
        os.makedirs(input_folder, exist_ok=True)
        os.makedirs(wildgs_output_root, exist_ok=True)

        dense_export_requested = bool(export_depth_every_frame)
        effective_depth_stride = max(1, int(depth_export_stride or (1 if dense_export_requested else 1)))
        effective_pose_stride = max(1, int(pose_export_stride or (1 if dense_export_requested else 1)))
        if dense_export_requested and effective_depth_stride != effective_pose_stride:
            raise ValueError(
                "Dense WildGS export requires depth_export_stride and pose_export_stride "
                "to match so depth maps and camera poses stay frame-aligned."
            )
        strict_full_frame_dense = bool(extract_every_input_frame and dense_export_requested)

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
        if frame_stride is not None and int(frame_stride) < 1:
            raise ValueError("frame_stride must be >= 1 when provided.")
        requested_frame_stride = max(1, int(frame_stride)) if frame_stride is not None else None
        extraction_fps = None if (extract_every_input_frame or requested_frame_stride is not None) else (fps_override or slam_fps)
        n_frames, H, W, frame_metadata = _extract_frames(
            video_path,
            input_folder,
            fps=extraction_fps,
            frame_stride=requested_frame_stride,
            extract_every_input_frame=bool(extract_every_input_frame),
        )
        target_fps = float(frame_metadata.get("effective_slam_fps") or extraction_fps or slam_fps)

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
        K["dense_export"] = dense_export_requested

        gpu_state_at_start = _snapshot_gpu_state()
        if min_free_gpu_memory_mb:
            free_values = [
                int(gpu.get("memory_free_mb", -1))
                for gpu in gpu_state_at_start
                if isinstance(gpu.get("memory_free_mb"), int)
            ]
            if not free_values:
                raise RuntimeError(
                    "WildGS GPU free memory could not be determined: "
                    f"required={int(min_free_gpu_memory_mb)}MB gpu_state={gpu_state_at_start}"
                )
            max_free = max(free_values)
            if max_free < int(min_free_gpu_memory_mb):
                raise RuntimeError(
                    "WildGS GPU free memory below required threshold: "
                    f"required={int(min_free_gpu_memory_mb)}MB max_free={max_free}MB "
                    f"gpu_state={gpu_state_at_start}"
                )

        # ---- run SLAM ----
        paths: dict[str, Any] | None = None
        try:
            paths = runner.run(
                input_folder=input_folder,
                output_dir=wildgs_output_root,
                intrinsics=K,
                run_id=_SCENE_NAME,
                log_dir=wildgs_output_root,
            )
        except Exception as exc:
            dependency_metadata = _metric3d_dependency_metadata(
                metric3d_repo_dir,
                metric3d_depth_model,
                droid_pretrained,
            )
            raise RuntimeError(
                f"WildGS execution failed for tag={tag}, output_root={wildgs_output_root}, "
                f"dependency_metadata={json.dumps(dependency_metadata, ensure_ascii=False)}: {exc}"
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
        wildgs_failure_context = _format_wildgs_paths_context(paths)

        # ---- convert trajectory → JSONL ----
        camera_poses_file_id: str | None = None
        num_poses = 0
        pose_metadata: dict[str, Any] = {
            "pose_export_stride": effective_pose_stride,
            "pose_frame_count": 0,
            "failed_pose_frames": [],
            "pose_source": None,
        }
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
            if dense_export_requested:
                pose_records: list[dict[str, Any]] = []
                if os.path.exists(video_npz_path):
                    try:
                        npz_data = np.load(video_npz_path)
                        try:
                            npz_keys = list(npz_data.files)
                        finally:
                            npz_data.close()
                    except Exception as exc:
                        npz_keys = [f"<failed to read keys: {exc}>"]
                    logger.info(
                        "WildGS dense pose export using video.npz keyframes: path=%s keys=%s fps=%.3f frame_count=%d stride=%d",
                        video_npz_path,
                        npz_keys,
                        float(target_fps or 15.0),
                        n_frames,
                        effective_pose_stride,
                    )
                    pose_records = _video_npz_pose_records(
                        video_npz_path,
                        intrinsics_for_jsonl,
                        fps=target_fps or 15.0,
                        source="wildgs",
                    )
                elif paths.get("tum_traj_path") and os.path.exists(paths["tum_traj_path"]):
                    logger.info("WildGS dense pose export using TUM traj: %s", paths["tum_traj_path"])
                    pose_records = _tum_pose_records(paths["tum_traj_path"], intrinsics_for_jsonl)
                else:
                    logger.warning(
                        "WildGS produced no usable camera trajectory for dense export: scene_dir=%s",
                        scene_dir,
                    )

                dense_records, pose_metadata = _resample_pose_records(
                    pose_records,
                    frame_count=n_frames,
                    fps=target_fps or 15.0,
                    intrinsics=intrinsics_for_jsonl,
                    pose_export_stride=effective_pose_stride,
                )
                num_poses = _write_pose_records_jsonl(dense_records, jsonl_path)
                expected_pose_frames = _expected_export_frames(n_frames, effective_pose_stride)
                pose_line_count, missing_pose_frames, unexpected_pose_frames = _validate_pose_jsonl_frames(
                    jsonl_path,
                    expected_pose_frames,
                )
                pose_metadata["missing_pose_frames"] = missing_pose_frames
                pose_metadata["unexpected_pose_frames"] = unexpected_pose_frames
                logger.info("[WildGS] camera_poses count: %d", pose_line_count)
                interpolated_pose_frames = list(pose_metadata.get("pose_interpolated_frames") or [])
                if (
                    pose_metadata.get("failed_pose_frames")
                    or missing_pose_frames
                    or unexpected_pose_frames
                    or num_poses != len(expected_pose_frames)
                    or pose_line_count != len(expected_pose_frames)
                    or (strict_full_frame_dense and interpolated_pose_frames)
                ):
                    raise RuntimeError(
                        "Dense WildGS pose export incomplete: "
                        f"expected={len(expected_pose_frames)} got={num_poses} "
                        f"jsonl_lines={pose_line_count} "
                        f"failed={pose_metadata.get('failed_pose_frames')} "
                        f"missing={missing_pose_frames} unexpected={unexpected_pose_frames} "
                        f"interpolated={interpolated_pose_frames}"
                    )
            elif paths.get("tum_traj_path") and os.path.exists(paths["tum_traj_path"]):
                logger.info("WildGS trajectory export using TUM traj: %s", paths["tum_traj_path"])
                num_poses = _tum_to_jsonl(paths["tum_traj_path"], jsonl_path, intrinsics_for_jsonl)
                pose_metadata.update({
                    "pose_frame_count": num_poses,
                    "pose_source": "wildgs",
                })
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
                pose_metadata.update({
                    "pose_frame_count": num_poses,
                    "pose_source": "video_npz_fallback",
                })
            else:
                logger.warning(
                    "WildGS produced no usable camera trajectory: no TUM traj and no video.npz "
                    "(scene_dir=%s)",
                    scene_dir,
                )

            if os.path.exists(jsonl_path) and num_poses > 0:
                if not dense_export_requested:
                    logger.info("[WildGS] camera_poses count: %d", num_poses)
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
                f"jsonl_path={jsonl_path}: {exc}\n{wildgs_failure_context}"
            ) from exc

        # ---- save static Gaussian map ----
        static_map_file_id: str | None = None
        if paths.get("final_gs_path") and os.path.exists(paths["final_gs_path"]):
            try:
                static_map_file_id = file_svc.save_output(Path(paths["final_gs_path"]))
            except Exception as exc:
                raise RuntimeError(
                    f"WildGS post-process failed while saving final_gs output: "
                    f"final_gs_path={paths['final_gs_path']}: {exc}\n{wildgs_failure_context}"
                ) from exc

        # ---- extract and pack dynamic prior ----
        dynamic_prior_file_id: str | None = None
        prior_dir = os.path.join(scene_dir, "dynamic_prior")
        try:
            _extract_dynamic_prior(scene_dir, prior_dir)
            if os.path.isdir(prior_dir) and any(Path(prior_dir).iterdir()):
                prior_tar = os.path.join(job_dir, "dynamic_prior.tar.gz")
                logger.info("[WildGS] packaging artifact: %s", prior_tar)
                _pack_tar(prior_dir, prior_tar)
                dynamic_prior_file_id = file_svc.save_output(Path(prior_tar))
        except Exception as exc:
            raise RuntimeError(
                f"WildGS post-process failed while preparing dynamic prior: "
                f"scene_dir={scene_dir}, prior_dir={prior_dir}: {exc}\n{wildgs_failure_context}"
            ) from exc

        # ---- extract and pack per-frame metric depth maps ----
        depth_maps_file_id: str | None = None
        depth_maps_dir = os.path.join(scene_dir, "depth_maps")
        depth_metadata: dict[str, Any] = {
            "depth_export_stride": effective_depth_stride,
            "depth_frame_count": 0,
            "failed_depth_frames": [],
            "depth_unit": "meter",
        }
        try:
            if dense_export_requested:
                extracted, depth_metadata = _export_depth_maps_for_frames(
                    scene_dir,
                    video_npz_path if os.path.exists(video_npz_path) else None,
                    depth_maps_dir,
                    frame_count=n_frames,
                    depth_export_stride=effective_depth_stride,
                )
                expected_depth_frames = _expected_export_frames(n_frames, effective_depth_stride)
                expected_depth_count = len(expected_depth_frames)
                missing_depth_files = _validate_contiguous_depth_files(depth_maps_dir, expected_depth_frames)
                depth_metadata["missing_depth_frames"] = missing_depth_files
                depth_metadata["depth_frames"] = _depth_frame_indices(depth_maps_dir)
                logger.info("[WildGS] depth_maps count: %d", int(depth_metadata.get("depth_frame_count", 0)))
                interpolated_depth_frames = list(depth_metadata.get("depth_interpolated_frames") or [])
                if (
                    not extracted
                    or depth_metadata.get("failed_depth_frames")
                    or missing_depth_files
                    or int(depth_metadata.get("depth_frame_count", 0)) != expected_depth_count
                    or (strict_full_frame_dense and interpolated_depth_frames)
                ):
                    raise RuntimeError(
                        "Dense WildGS depth export incomplete: "
                        f"expected={expected_depth_count} "
                        f"got={depth_metadata.get('depth_frame_count')} "
                        f"failed={depth_metadata.get('failed_depth_frames')} "
                        f"missing={missing_depth_files} "
                        f"interpolated={interpolated_depth_frames} "
                        f"sources={depth_metadata.get('depth_input_sources')}"
                    )
            else:
                extracted = _extract_depth_maps(scene_dir, depth_maps_dir)
                if extracted and os.path.isdir(extracted):
                    depth_count = len(list(Path(extracted).glob("*.npy")))
                    depth_metadata.update({
                        "depth_frame_count": depth_count,
                        "depth_frames": _depth_frame_indices(extracted),
                        "depth_source": "wildgs",
                    })
                    logger.info("[WildGS] depth_maps count: %d", depth_count)

            if extracted and os.path.isdir(extracted) and any(Path(extracted).iterdir()):
                depth_tar = os.path.join(job_dir, "depth_maps.tar.gz")
                logger.info("[WildGS] packaging artifact: %s", depth_tar)
                _pack_tar(extracted, depth_tar)
                depth_maps_file_id = file_svc.save_output(Path(depth_tar))
                logger.info("Packed depth maps: %s file_id=%s", depth_tar, depth_maps_file_id)
        except Exception as exc:
            if dense_export_requested:
                raise RuntimeError(
                    f"WildGS post-process failed while preparing dense depth maps: "
                    f"scene_dir={scene_dir}, depth_maps_dir={depth_maps_dir}: {exc}\n{wildgs_failure_context}"
                ) from exc
            logger.warning("WildGS post-process: depth map export failed (non-fatal): %s", exc)

        # ---- quality metric ----
        exported_frame_count = len(range(0, n_frames, effective_pose_stride)) if dense_export_requested else num_poses
        slam_quality = round(min(num_poses / max(exported_frame_count or n_frames, 1), 1.0), 3) if n_frames > 0 else 0.0
        failed_depth_frames = list(depth_metadata.get("failed_depth_frames") or [])
        failed_pose_frames = list(pose_metadata.get("failed_pose_frames") or [])
        metadata = {
            **frame_metadata,
            "frame_count": n_frames,
            "num_frames": n_frames if dense_export_requested else num_poses,
            "depth_frame_count": int(depth_metadata.get("depth_frame_count", 0)),
            "pose_frame_count": int(pose_metadata.get("pose_frame_count", num_poses) or num_poses),
            "depth_export_stride": effective_depth_stride,
            "pose_export_stride": effective_pose_stride,
            "frame_index_base": 0,
            "depth_unit": depth_metadata.get("depth_unit", "meter"),
            "failed_depth_frames": failed_depth_frames,
            "failed_pose_frames": failed_pose_frames,
            "missing_depth_frames": list(depth_metadata.get("missing_depth_frames") or []),
            "missing_pose_frames": list(pose_metadata.get("missing_pose_frames") or []),
            "unexpected_pose_frames": list(pose_metadata.get("unexpected_pose_frames") or []),
            "export_depth_every_frame": dense_export_requested,
            "fps": float(target_fps or slam_fps),
            "depth_source": depth_metadata.get("depth_source"),
            "pose_source": pose_metadata.get("pose_source"),
            "depth_input_sources": depth_metadata.get("depth_input_sources", []),
            "stdout_log_path": paths.get("stdout_log_path"),
            "stderr_log_path": paths.get("stderr_log_path"),
            "runtime_cfg_path": paths.get("runtime_cfg_path"),
            "command": paths.get("command"),
            "process_pid": paths.get("pid"),
            "process_returncode": paths.get("return_code"),
            "expected_output_paths": paths.get("expected_output_paths", {}),
            "wildgs_run_timeout_sec": paths.get("wildgs_run_timeout_sec", effective_run_timeout_sec),
            "wildgs_no_output_timeout_sec": paths.get("wildgs_no_output_timeout_sec", wildgs_no_output_timeout_sec),
            "gpu_state_at_start": gpu_state_at_start,
            "min_free_gpu_memory_mb": min_free_gpu_memory_mb,
            "metric3d_repo_dir": paths.get("metric3d_repo_dir") or metric3d_repo_dir,
            "metric3d_hubconf_exists": _metric3d_dependency_metadata(metric3d_repo_dir, metric3d_depth_model, droid_pretrained)["metric3d_hubconf_exists"],
            "metric3d_depth_model": paths.get("metric3d_depth_model") or metric3d_depth_model,
            "droid_pretrained": droid_pretrained,
            "preflight_metadata": paths.get("preflight_metadata", {}),
        }
        if dense_export_requested:
            metadata["depth_exact_frame_count"] = len(depth_metadata.get("depth_exact_frames", []))
            metadata["depth_interpolated_frame_count"] = len(depth_metadata.get("depth_interpolated_frames", []))
            metadata["pose_exact_frame_count"] = len(pose_metadata.get("pose_exact_frames", []))
            metadata["pose_interpolated_frame_count"] = len(pose_metadata.get("pose_interpolated_frames", []))
            metadata["depth_frames"] = list(depth_metadata.get("depth_frames") or [])

        logger.info(
            "[WildGS] uploaded artifact file_ids: camera_poses=%s static_map=%s dynamic_prior=%s depth_maps=%s",
            camera_poses_file_id,
            static_map_file_id,
            dynamic_prior_file_id,
            depth_maps_file_id,
        )

        result_payload = {
            "camera_poses_file_id": camera_poses_file_id,
            "static_map_file_id": static_map_file_id,
            "dynamic_prior_file_id": dynamic_prior_file_id,
            "depth_maps_file_id": depth_maps_file_id,
            "num_frames": n_frames if dense_export_requested else num_poses,
            "slam_quality": slam_quality,
            "run_dir": scene_dir,
            "output_root": paths["wildgs_output_root"],
            "job_dir": job_dir,
            "metadata": metadata,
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
    parser.add_argument("--timeout-sec", type=int, default=3600)
    parser.add_argument("--wildgs-run-timeout-sec", type=int, default=None)
    parser.add_argument("--wildgs-no-output-timeout-sec", type=int, default=600)
    parser.add_argument("--wildgs-progress-check-interval-sec", type=float, default=5.0)
    parser.add_argument("--min-free-gpu-memory-mb", type=int, default=0)
    parser.add_argument("--metric3d-repo-dir", type=str, default=_DEFAULT_METRIC3D_REPO_DIR)
    parser.add_argument("--metric3d-depth-model", type=str, default=_DEFAULT_METRIC3D_DEPTH_MODEL)
    parser.add_argument("--metric3d-preflight-load", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--metric3d-preflight-timeout-sec", type=int, default=300)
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
        wildgs_run_timeout_sec=getattr(args, "wildgs_run_timeout_sec", None),
        wildgs_no_output_timeout_sec=int(getattr(args, "wildgs_no_output_timeout_sec", 600)),
        wildgs_progress_check_interval_sec=float(getattr(args, "wildgs_progress_check_interval_sec", 5.0)),
        min_free_gpu_memory_mb=int(getattr(args, "min_free_gpu_memory_mb", 0)),
        metric3d_repo_dir=getattr(args, "metric3d_repo_dir", _DEFAULT_METRIC3D_REPO_DIR),
        metric3d_depth_model=getattr(args, "metric3d_depth_model", _DEFAULT_METRIC3D_DEPTH_MODEL),
        metric3d_preflight_load=bool(getattr(args, "metric3d_preflight_load", True)),
        metric3d_preflight_timeout_sec=int(getattr(args, "metric3d_preflight_timeout_sec", 300)),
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
