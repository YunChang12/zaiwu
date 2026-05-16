"""
StreamSplat MCP Server.

Uses the ``streamsplat`` pip package (editable install) to perform feed-forward
online dynamic 3D reconstruction from uncalibrated video streams via Gaussian
splatting.

Usage:
    python -m zaiwu.services.streamsplat.server \\
        --checkpoint-path /path/to/model.safetensors \\
        [--device cuda] \\
        [--frame-gap 3]

Prerequisites:
    pip install streamsplat
"""
from __future__ import annotations

import argparse
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_splat_weights(model: Any, checkpoint_path: str, device: str, compile: bool = False) -> None:
    """Load a .safetensors checkpoint into SplatModel (mirrors splat_inference.load_model_weights)."""
    from safetensors.torch import load_file
    if not (checkpoint_path and os.path.exists(checkpoint_path)):
        raise FileNotFoundError(f"StreamSplat checkpoint not found: {checkpoint_path}")
    logger.info("Loading weights from %s", checkpoint_path)
    state_dict = load_file(checkpoint_path, device=device)
    new_state = OrderedDict()
    for k, v in state_dict.items():
        if "_orig_mod." in k and not compile:
            k = k.replace("_orig_mod.", "")
        if "_orig_mod." not in k and compile:
            k = k.replace("model.", "model._orig_mod.", 1)
        new_state[k] = v
    model.load_state_dict(new_state, strict=False)


def _preprocess(
    frames_np: list[np.ndarray],
    depths_np: list[np.ndarray],
    device: str,
) -> tuple:
    """Convert raw numpy frames/depths to model-ready tensors."""
    import torch
    n = len(frames_np)
    timestamps = np.arange(n, dtype=np.float32)

    t_frames = torch.from_numpy(np.stack(frames_np)).float().to(device) / 255.0  # [V,H,W,C]
    t_frames = t_frames.permute(0, 3, 1, 2).unsqueeze(0)                         # [1,V,C,H,W]

    t_depths = torch.from_numpy(np.stack(depths_np)).float().to(device)          # [V,H,W]
    t_depths = t_depths.unsqueeze(1).unsqueeze(0)                                 # [1,V,1,H,W]

    t_ts = torch.tensor(timestamps, dtype=torch.float32, device=device).unsqueeze(0)  # [1,V]
    t_ts = t_ts / (t_ts[..., -1].unsqueeze(-1) + 1e-8)

    max_d = t_depths.flatten(1).max(dim=1)[0][:, None, None, None, None]
    min_d = t_depths.flatten(1).min(dim=1)[0][:, None, None, None, None]
    t_depths_norm = (t_depths - min_d) / (max_d - min_d + 1e-8)

    return t_frames, t_depths_norm, t_ts


def _read_frame(path: str, H: int, W: int) -> np.ndarray:
    import cv2
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)


def _read_depth(path: str | None, H: int, W: int) -> np.ndarray:
    import cv2
    if not path or not os.path.exists(path):
        return np.zeros((H, W), dtype=np.float32)
    if path.endswith(".npy"):
        d = np.load(path)
    elif path.endswith(".exr"):
        d = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_UNCHANGED)
    else:
        d = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
    if d is None:
        return np.zeros((H, W), dtype=np.float32)
    return cv2.resize(d.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def _save_gaussians_ply(
    pred_gs: dict,
    output_dir: str,
    idx: int,
) -> tuple[str, str]:
    """Save Gaussian parameters as standard PLY (xyz+rgb) and full 3DGS PLY.

    Args:
        pred_gs: dict with keys ``xyz`` [B,N,T,3], ``rgb`` [B,N,3],
                 ``scale`` [B,N,T,1], ``rotation`` [B,N,T,4], ``opacity`` [B,N,1].
        output_dir: directory to write PLY files into.
        idx: numeric suffix for file uniqueness.

    Returns:
        (points_path, gaussians_path) — absolute paths of the two PLY files.
    """
    import torch
    from plyfile import PlyData, PlyElement

    # Extract arrays — use static position (t=0) for the standard PLY
    xyz_all = pred_gs["xyz"]       # [B, N, T, 3]
    rgb_all = pred_gs["rgb"]       # [B, N, 3]

    # Flatten batches: [sum(N_b), ...]
    if isinstance(xyz_all, torch.Tensor):
        xyz_t0 = xyz_all[:, :, 0, :].reshape(-1, 3).cpu().numpy()       # static positions
        rgb_np = rgb_all.reshape(-1, 3).cpu().numpy()
    else:
        xyz_t0 = np.asarray(xyz_all).reshape(-1, 3)
        rgb_np = np.asarray(rgb_all).reshape(-1, 3)

    # Clamp RGB to [0, 255] uint8
    rgb_u8 = np.clip(rgb_np * 255 if rgb_np.max() <= 1.0 + 1e-6 else rgb_np, 0, 255).astype(np.uint8)

    n_pts = xyz_t0.shape[0]

    # --- Standard PLY (xyz + rgb) ---
    dtype_std = [("x", "f4"), ("y", "f4"), ("z", "f4"),
                 ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    vertices_std = np.empty(n_pts, dtype=dtype_std)
    vertices_std["x"] = xyz_t0[:, 0]
    vertices_std["y"] = xyz_t0[:, 1]
    vertices_std["z"] = xyz_t0[:, 2]
    vertices_std["red"] = rgb_u8[:, 0]
    vertices_std["green"] = rgb_u8[:, 1]
    vertices_std["blue"] = rgb_u8[:, 2]

    points_path = os.path.join(output_dir, f"points_{idx}.ply")
    PlyData([PlyElement.describe(vertices_std, "vertex")], text=False).write(points_path)

    # --- 3DGS PLY (full Gaussian attributes) ---
    import torch as _torch

    scale_all = pred_gs["scale"]        # [B, N, T, 1]
    rotation_all = pred_gs["rotation"]  # [B, N, T, 4]
    opacity_all = pred_gs["opacity"]    # [B, N, 1]

    if isinstance(scale_all, _torch.Tensor):
        scale_t0 = scale_all[:, :, 0, :].reshape(-1, 1).cpu().numpy()
        rot_t0 = rotation_all[:, :, 0, :].reshape(-1, 4).cpu().numpy()
        opacity_np = opacity_all.reshape(-1, 1).cpu().numpy()
    else:
        scale_t0 = np.asarray(scale_all).reshape(-1, 1)
        rot_t0 = np.asarray(rotation_all).reshape(-1, 4)
        opacity_np = np.asarray(opacity_all).reshape(-1, 1)

    # Expand isotropic scale to 3D
    scale_3d = np.broadcast_to(scale_t0, (n_pts, 3)).copy()

    dtype_gs = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
        ("opacity", "f4"),
    ]
    vertices_gs = np.empty(n_pts, dtype=dtype_gs)
    vertices_gs["x"] = xyz_t0[:, 0]
    vertices_gs["y"] = xyz_t0[:, 1]
    vertices_gs["z"] = xyz_t0[:, 2]
    vertices_gs["red"] = rgb_u8[:, 0]
    vertices_gs["green"] = rgb_u8[:, 1]
    vertices_gs["blue"] = rgb_u8[:, 2]
    vertices_gs["scale_0"] = scale_3d[:, 0]
    vertices_gs["scale_1"] = scale_3d[:, 1]
    vertices_gs["scale_2"] = scale_3d[:, 2]
    vertices_gs["rot_0"] = rot_t0[:, 0]
    vertices_gs["rot_1"] = rot_t0[:, 1]
    vertices_gs["rot_2"] = rot_t0[:, 2]
    vertices_gs["rot_3"] = rot_t0[:, 3]
    vertices_gs["opacity"] = opacity_np[:, 0]

    gaussians_path = os.path.join(output_dir, f"gaussians_{idx}.ply")
    PlyData([PlyElement.describe(vertices_gs, "vertex")], text=False).write(gaussians_path)

    logger.info("Saved %d Gaussians → %s (std) + %s (3DGS)", n_pts, points_path, gaussians_path)
    return points_path, gaussians_path


def _extract_frames_from_video(video_path: str, frame_gap: int) -> list[np.ndarray]:
    """Extract every frame_gap-th frame from a video file as RGB numpy arrays."""
    import cv2
    cap = cv2.VideoCapture(str(Path(video_path).expanduser()))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    frames: list[np.ndarray] = []
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % frame_gap == 0:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    if len(frames) < 2:
        raise ValueError(
            f"Need ≥2 keyframes after stride={frame_gap}; "
            f"got {len(frames)} from {idx} total frames in {video_path}."
        )
    return frames


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

def create_mcp_server(
    checkpoint_path: str,
    device: str = "cuda",
    output_dir: str = "/tmp/zaiwu/runs/streamsplat",
    frame_gap: int = 3,
    image_height: int = 288,
    image_width: int = 512,
    compile: bool = False,
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 500,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
):
    """Build and return a FastMCP server for dynamic 3D reconstruction."""
    from mcp.server.fastmcp import FastMCP
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes

    out_path = Path(output_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    file_svc = FileService(storage_dir, max_upload_mb)
    queue_runtime: QueuedServiceRuntime | None = None

    target_device = device
    state_lock = threading.RLock()
    _state: dict[str, Any] = {"model": None, "active_device": device}

    # ------------------------------------------------------------------
    # Model lifecycle helpers
    # ------------------------------------------------------------------

    def _make_opt():
        from configs.options_inference import Options
        opt = Options()
        opt.resume = checkpoint_path
        opt.compile = compile
        opt.image_height = image_height
        opt.image_width = image_width
        opt.input_frames = 1
        opt.output_frames = frame_gap + 1
        opt.epoch = 0
        return opt

    def _ensure_model() -> Any:
        if _state["model"] is not None:
            return _state["model"]
        from model.splat_model_inference import SplatModel
        logger.info("Initializing SplatModel on %s (checkpoint=%s)…", target_device, checkpoint_path)
        model = SplatModel(_make_opt()).to(target_device)
        _load_splat_weights(model, checkpoint_path, target_device, compile)
        model.eval()
        _state["model"] = model
        logger.info("SplatModel ready on %s.", target_device)
        return model

    # ------------------------------------------------------------------
    # Reconstruction core
    # ------------------------------------------------------------------

    def _run_reconstruction(
        video_path: str,
        depths_npy: str | None,
        run_output_dir: str,
        fps: int,
        batch_size: int,
    ) -> dict[str, Any]:
        import torch
        import imageio

        H, W = image_height, image_width
        num_out = frame_gap + 1

        logger.info("Extracting keyframes from %s (stride=%d)…", video_path, frame_gap)
        frames_np = _extract_frames_from_video(video_path, frame_gap)
        import cv2
        frames_np = [cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) for f in frames_np]
        n = len(frames_np)
        logger.info("Extracted %d keyframes", n)

        depths_np: list[np.ndarray]
        if depths_npy:
            import cv2
            depth_3d = np.load(str(Path(depths_npy).expanduser()))  # [N_d, H_d, W_d]
            N_d = depth_3d.shape[0]
            if N_d >= n:
                indices = np.round(np.linspace(0, N_d - 1, n)).astype(int)
                sel = depth_3d[indices]  # [n, H_d, W_d]
                depths_np = [
                    cv2.resize(sel[i].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                    for i in range(n)
                ]
            else:
                logger.warning(
                    "Depth frame count (%d) < keyframe count (%d); using zero depths.",
                    N_d, n,
                )
                depths_np = [np.zeros((H, W), dtype=np.float32)] * n
        else:
            depths_np = [np.zeros((H, W), dtype=np.float32)] * n

        cur_dev = _state["active_device"]
        frames_t, depths_t, _ = _preprocess(frames_np, depths_np, cur_dev)
        original_frames = frames_t.clone()

        V = frames_t.shape[1]
        B_new = V - 1

        C = frames_t.shape[2]
        fixed_ts = torch.linspace(0.0, 1.0, num_out, device=cur_dev, dtype=frames_t.dtype)

        def _build_batch(start: int, end: int):
            """Build input tensors for a batch of frame pairs on-the-fly."""
            bs = end - start
            bf = torch.zeros((bs, num_out, C, H, W), device=cur_dev, dtype=frames_t.dtype)
            bd = torch.zeros((bs, num_out, 1, H, W), device=cur_dev, dtype=depths_t.dtype)
            for j, k in enumerate(range(start, end)):
                bf[j, 0] = frames_t[0, k]
                bf[j, -1] = frames_t[0, k + 1]
                if num_out > 2:
                    bf[j, 1:-1] = frames_t[0, k].unsqueeze(0).expand(num_out - 2, -1, -1, -1)
                bd[j, 0] = depths_t[0, k]
                bd[j, -1] = depths_t[0, k + 1]
                if num_out > 2:
                    bd[j, 1:-1] = depths_t[0, k].unsqueeze(0).expand(num_out - 2, -1, -1, -1)
            bt = fixed_ts.unsqueeze(0).expand(bs, -1).clone()
            return bf, bd, bt

        model = _ensure_model()
        pred_list = []
        gs_list = []
        with torch.no_grad():
            for i in range(0, B_new, batch_size):
                end = min(i + batch_size, B_new)
                batch_frames, batch_depths, batch_ts = _build_batch(i, end)
                out = model({
                    "frames": batch_frames,
                    "depths": batch_depths,
                    "timestamps": batch_ts,
                })
                pred_list.append(out["pred_frames"])
                if "pred_gs" in out:
                    gs_list.append(out["pred_gs"])
                del batch_frames, batch_depths, batch_ts
        pred = torch.cat(pred_list, dim=0)  # [B_new, num_out, C, H, W]

        # Merge Gaussian parameters across batches
        merged_gs: dict[str, Any] | None = None
        if gs_list:
            merged_gs = {}
            for key in gs_list[0]:
                vals = [g[key] for g in gs_list]
                if isinstance(vals[0], torch.Tensor):
                    merged_gs[key] = torch.cat(vals, dim=0)
                else:
                    merged_gs[key] = vals
            gs_list.clear()

        os.makedirs(run_output_dir, exist_ok=True)
        idx = 0
        while os.path.exists(os.path.join(run_output_dir, f"render_video_{idx}.mp4")):
            idx += 1
        render_path = os.path.join(run_output_dir, f"render_video_{idx}.mp4")
        input_path = os.path.join(run_output_dir, f"input_video_{idx}.mp4")

        with imageio.get_writer(render_path, fps=fps, codec="libx264", quality=8) as w:
            for pair_idx in range(pred.shape[0]):
                for fi in range(pred.shape[1]):
                    if pair_idx > 0 and fi == 0:
                        continue
                    frame_np = (pred[pair_idx, fi].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    w.append_data(frame_np)

        input_fps = max(1, fps // frame_gap)
        with imageio.get_writer(input_path, fps=input_fps, codec="libx264", quality=8) as w:
            for vi in range(original_frames.shape[1]):
                frame_np = (original_frames[0, vi].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                w.append_data(frame_np)

        total_output = pred.shape[0] * (num_out - 1) + 1
        logger.info("Reconstruction done → %s  (%d output frames)", render_path, total_output)

        # Export Gaussian PLY files
        points_path: str | None = None
        gaussians_path: str | None = None
        if merged_gs is not None:
            try:
                points_path, gaussians_path = _save_gaussians_ply(merged_gs, run_output_dir, idx)
            except Exception as exc:
                logger.warning("Failed to save Gaussian PLY files: %s", exc)

        return {
            "render_video": render_path,
            "input_video": input_path,
            "num_input_frames": n,
            "num_output_frames": total_output,
            "frame_gap": frame_gap,
            "resolution": [H, W],
            "points_ply": points_path,
            "gaussians_ply": gaussians_path,
        }

    # ------------------------------------------------------------------
    # MCP tool definitions
    # ------------------------------------------------------------------

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("dynamic-reconstruction", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    @mcp.tool()
    def streamsplat_info() -> dict[str, Any]:
        """Return configuration and status of the StreamSplat model instance."""
        payload = {
            "backend": "streamsplat:direct",
            "checkpoint_path": checkpoint_path,
            "device": target_device,
            "frame_gap": frame_gap,
            "image_height": image_height,
            "image_width": image_width,
            "output_frames_per_pair": frame_gap + 1,
            "compile": compile,
            "output_dir": str(out_path),
        }
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    @mcp.tool()
    def reconstruct(
        video_file_id: str,
        depths_file_id: str | None = None,
        fps: int = 24,
        batch_size: int = 8,
    ) -> dict[str, Any]:
        """
        Run feed-forward dynamic 3D reconstruction from a video file.

        Upload the input video (and optionally a depth .npy file) via the file
        service first, then pass their ``file_id`` values here.

        Reads every ``frame_gap``-th frame from the video (stride set at server
        startup), pairs consecutive keyframes, and interpolates temporal Gaussian
        splats between each pair. Writes the rendered and input videos to the file
        service storage.

        Args:
            video_file_id:   file_id of the input video file (.mp4, .mov, etc.).
            depths_file_id:  file_id of a single .npy depth file of shape
                             ``[N, H, W]`` (float32) produced by the
                             ``depth_anything3`` MCP (``estimate_from_video``).
                             Pass null to use zero depths.
            fps:             Frame rate of the rendered output video (default: 24).
            batch_size:      Frame pairs per forward pass (default: 8).

        Returns:
            {
              "render_file_id":    str,        # file_id of the rendered MP4
              "input_file_id":     str,        # file_id of the sub-sampled input MP4
              "points_file_id":    str | null,  # file_id of standard PLY (xyz+rgb)
              "gaussians_file_id": str | null,  # file_id of full 3DGS PLY
              "num_input_frames":  int,
              "num_output_frames": int,
              "frame_gap":         int,
              "resolution":        [int, int]
            }
        """
        with state_lock:
            video_path = str(file_svc.resolve(video_file_id))
            depths_npy = str(file_svc.resolve(depths_file_id)) if depths_file_id else None
            result = _run_reconstruction(
                video_path=video_path,
                depths_npy=depths_npy,
                run_output_dir=str(out_path),
                fps=fps,
                batch_size=batch_size,
            )
            render_file_id = file_svc.save_output(Path(result["render_video"]))
            input_file_id = file_svc.save_output(Path(result["input_video"]))
            points_file_id = None
            gaussians_file_id = None
            if result.get("points_ply"):
                points_file_id = file_svc.save_output(Path(result["points_ply"]))
            if result.get("gaussians_ply"):
                gaussians_file_id = file_svc.save_output(Path(result["gaussians_ply"]))
        return {
            "render_file_id": render_file_id,
            "input_file_id": input_file_id,
            "points_file_id": points_file_id,
            "gaussians_file_id": gaussians_file_id,
            "num_input_frames": result["num_input_frames"],
            "num_output_frames": result["num_output_frames"],
            "frame_gap": result["frame_gap"],
            "resolution": result["resolution"],
        }

    queue_runtime = QueuedServiceRuntime(
        service_id="services.streamsplat",
        jobs=JobManager(state_dir=job_state_dir),
        operations={"reconstruct": reconstruct},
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
    _cfg = load_service_config(_pre_args.config, "streamsplat")

    parser = argparse.ArgumentParser(
        description="StreamSplat MCP server."
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="TOML config file path (default: ~/.zaiwu/config.toml, section [streamsplat]).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Path to the StreamSplat .safetensors model checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device: 'cuda', 'cuda:1', 'cpu' (default: cuda).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/zaiwu/runs/streamsplat",
        help="Directory to save rendered MP4 files (default: /tmp/zaiwu/runs/streamsplat).",
    )
    parser.add_argument(
        "--frame-gap",
        type=int,
        default=3,
        help="Stride between sampled keyframes; fixes model output_frames=frame_gap+1 (default: 3).",
    )
    parser.add_argument(
        "--image-height",
        type=int,
        default=288,
        help="Model input resolution height (default: 288).",
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=512,
        help="Model input resolution width (default: 512).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        default=False,
        help="Enable torch.compile() (slower first run, faster sustained throughput).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port for SSE transport. If omitted, stdio transport is used.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host for SSE transport (default: 127.0.0.1).",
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
    args.checkpoint_path = resolve_path_setting(
        "streamsplat",
        "checkpoint_path",
        args.checkpoint_path,
        config_path=args.config,
    )
    return args


def main() -> None:
    import sys
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    if not args.checkpoint_path:
        logger.error(
            "--checkpoint-path is required "
            "(or set checkpoint_path in [streamsplat] of your config file)."
        )
        sys.exit(1)
    mcp_server = create_mcp_server(
        checkpoint_path=args.checkpoint_path,
        device=args.device,
        output_dir=args.output_dir,
        frame_gap=args.frame_gap,
        image_height=args.image_height,
        image_width=args.image_width,
        compile=args.compile,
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
