"""
GoTrack MCP Server.

Provides:
  - ``gotrack_estimate_pose``: full CNOS -> FoundPose -> GoTrack pose pipeline
    via the official ``scripts.inference_pose_estimation`` entrypoint.
  - ``gotrack_refine_pose``: legacy single-frame refinement/passthrough tool.
"""
from __future__ import annotations

import base64
import argparse
import importlib
import logging
import math
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime
from zaiwu.services.gotrack.pipeline import GoTrackPosePipelineRunner, discover_fastsam_checkpoint

logger = logging.getLogger(__name__)


def _to_bool(value: bool | str | int | None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "t", "yes", "y", "on"}:
            return True
        if v in {"0", "false", "f", "no", "n", "off"}:
            return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean value: {value!r}")


def _to_float_list(values: Any, size: int) -> list[float] | None:
    if not isinstance(values, list) or len(values) < size:
        return None
    try:
        out = [float(v) for v in values[:size]]
    except (TypeError, ValueError):
        return None
    return out if len(out) == size else None


def _quat_from_matrix(matrix: Any) -> list[float] | None:
    if not isinstance(matrix, list) or len(matrix) != 3:
        return None
    rows = matrix
    if not all(isinstance(row, list) and len(row) == 3 for row in rows):
        return None
    try:
        m00, m01, m02 = (float(rows[0][0]), float(rows[0][1]), float(rows[0][2]))
        m10, m11, m12 = (float(rows[1][0]), float(rows[1][1]), float(rows[1][2]))
        m20, m21, m22 = (float(rows[2][0]), float(rows[2][1]), float(rows[2][2]))
    except (TypeError, ValueError):
        return None

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s

    return _normalize_quat([qx, qy, qz, qw])


def _normalize_quat(quat: list[float]) -> list[float]:
    if len(quat) != 4:
        return [0.0, 0.0, 0.0, 1.0]
    norm = math.sqrt(sum(v * v for v in quat))
    if norm <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [float(v) / norm for v in quat]


def _extract_init_pose(init_pose: dict[str, Any] | None) -> tuple[list[float], list[float]]:
    if not isinstance(init_pose, dict):
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]
    translation = _to_float_list(init_pose.get("translation_world"), 3)
    orientation = _to_float_list(init_pose.get("orientation_quat"), 4)
    if orientation is None:
        orientation = _quat_from_matrix(init_pose.get("rotation_matrix"))
    if translation is None:
        translation = [0.0, 0.0, 0.0]
    if orientation is None:
        orientation = [0.0, 0.0, 0.0, 1.0]
    return translation, orientation


def _decode_image_bytes(image_b64: str | None) -> bytes | None:
    if not image_b64:
        return None
    if not isinstance(image_b64, str):
        return None
    try:
        return base64.b64decode(image_b64, validate=True)
    except Exception:
        try:
            # Some clients send RFC4648-friendly base64 without padding.
            return base64.b64decode(image_b64)
        except Exception:
            return None


def _normalize_backend_pose_output(
    output: dict[str, Any] | None,
    default_translation: list[float],
    default_orientation: list[float],
) -> tuple[list[float], list[float], float, bool, dict[str, Any]]:
    if not isinstance(output, dict):
        return default_translation, default_orientation, 0.35, False, {}

    translation = _to_float_list(output.get("translation_world"), 3) or default_translation
    orientation = _to_float_list(output.get("orientation_quat"), 4)
    if orientation is None:
        orientation = _quat_from_matrix(output.get("rotation_matrix"))
    if orientation is None:
        orientation = default_orientation

    raw_score = output.get("score")
    score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.85
    score = max(0.0, min(1.0, score))
    accepted = bool(output.get("accepted", True))

    metadata = output.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    return translation, orientation, score, accepted, metadata


def _build_backend_runner(
    backend_module: str | None,
    backend_class: str | None,
    backend_function: str,
    backend_kwargs: dict[str, Any],
    strict: bool,
) -> Callable[..., dict[str, Any] | None] | None:
    if not backend_module:
        return None
    try:
        module = importlib.import_module(backend_module)
    except Exception as exc:
        logger.warning("GoTrack backend module %s import failed: %s", backend_module, exc)
        if strict:
            raise
        return None

    # Class-based backend: module.MyRefiner(...).refine_pose(...)
    if backend_class:
        cls = getattr(module, backend_class, None)
        if cls is None:
            msg = f"backend_class {backend_class!r} not found in {backend_module}"
            logger.warning(msg)
            if strict:
                raise AttributeError(msg)
            return None
        try:
            runner = cls(**backend_kwargs)
        except Exception as exc:
            msg = f"failed to instantiate {backend_class} from {backend_module}: {exc}"
            logger.warning(msg)
            if strict:
                raise RuntimeError(msg) from exc
            return None

        if not hasattr(runner, "refine_pose"):
            msg = f"{backend_class} in {backend_module} lacks refine_pose(self, ...)"
            logger.warning(msg)
            if strict:
                raise AttributeError(msg)
            return None

        return getattr(runner, "refine_pose")

    fn = getattr(module, backend_function, None)
    if fn is None:
        fn = getattr(module, "refine_pose", None)
    if callable(fn):
        return fn

    msg = f"backend function {backend_function!r} not found in {backend_module}"
    logger.warning(msg)
    if strict:
        raise AttributeError(msg)
    return None


def create_mcp_server(
    enabled: bool = False,
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 500,
    repo_dir: str | None = None,
    checkpoint_path: str | None = None,
    device: str = "cuda",
    num_iterations_test: int = 5,
    crop_rel_pad: float = 0.1,
    crop_size: str = "280,280",
    background_type: str = "gray",
    score_threshold: float = 0.2,
    cache_dir: str | None = None,
    python_bin: str | None = None,
    output_dir: str = "/tmp/zaiwu/runs/gotrack",
    fastsam_checkpoint_path: str | None = None,
    torch_home: str | None = None,
    timeout_sec: int = 7200,
    debug: bool = False,
    template_cache_enabled: bool = True,
    template_cache_dir: str | None = None,
    backend_module: str | None = None,
    backend_class: str | None = None,
    backend_function: str = "refine_pose",
    backend_kwargs_json: str = "{}",
    strict: bool = False,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
) -> Any:
    """Build and return a FastMCP server for GoTrack pose estimation."""
    from mcp.server.fastmcp import FastMCP
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes

    file_svc = FileService(storage_dir, max_upload_mb)
    queue_runtime: QueuedServiceRuntime | None = None

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("gotrack", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    pipeline_runner = GoTrackPosePipelineRunner(
        repo_dir=repo_dir,
        checkpoint_path=checkpoint_path,
        python_bin=python_bin,
        fastsam_checkpoint_path=fastsam_checkpoint_path,
        output_dir=output_dir,
        torch_home=torch_home,
        timeout_sec=int(timeout_sec),
        num_workers=0,
        num_iterations_refinement=int(num_iterations_test),
        debug=bool(debug),
        template_cache_enabled=bool(template_cache_enabled),
        template_cache_dir=template_cache_dir,
    )

    def _resolve_input_file(
        *,
        path_value: str | None,
        file_id: str | None,
        label: str,
    ) -> Path:
        if file_id:
            try:
                resolved = file_svc.resolve(file_id)
            except Exception as exc:
                raise ValueError(f"{label}_file_id could not be resolved: {file_id}") from exc
        elif path_value:
            resolved = Path(path_value).expanduser().resolve()
        else:
            raise ValueError(f"Either {label}_file_id or {label}_path is required.")
        if not resolved.is_file():
            raise FileNotFoundError(f"{label} does not exist or is not a file: {resolved}")
        return resolved

    backend_kwargs: dict[str, Any] = {}
    try:
        parsed_kwargs = json.loads(backend_kwargs_json) if backend_kwargs_json else {}
        if isinstance(parsed_kwargs, dict):
            backend_kwargs = parsed_kwargs
    except Exception:
        logger.warning("Invalid --backend-kwargs JSON. Using empty dict.")

    if (repo_dir or checkpoint_path) and not backend_module:
        backend_module = "zaiwu.services.gotrack.backend"
        backend_class = "GoTrackRefinerBackend"
        crop_size_parts = [int(p.strip()) for p in str(crop_size).split(",") if p.strip()]
        if len(crop_size_parts) < 2:
            crop_size_parts = [280, 280]
        backend_kwargs = {
            "repo_dir": repo_dir,
            "checkpoint_path": checkpoint_path,
            "device": device,
            "num_iterations_test": int(num_iterations_test),
            "crop_rel_pad": float(crop_rel_pad),
            "crop_size": crop_size_parts[:2],
            "background_type": background_type,
            "score_threshold": float(score_threshold),
            "cache_dir": cache_dir,
            "debug": bool(debug),
            **backend_kwargs,
        }

    backend_runner = _build_backend_runner(
        backend_module,
        backend_class,
        backend_function,
        backend_kwargs,
        strict,
    )

    if not enabled:
        logger.warning(
            "Gotrack MCP server started with enabled=false; legacy refine uses passthrough "
            "and gotrack_estimate_pose will raise until enabled=true."
        )

    @mcp.tool()
    def gotrack_refine_pose(
        *,
        object_id: str,
        frame_idx: int,
        timestamp_sec: float = 0.0,
        track_direction: str = "forward",
        anchor_frame_idx: int | None = None,
        image_b64: str | None = None,
        mesh_path: str | None = None,
        mesh_file_id: str | None = None,
        bbox_xyxy: list[float] | None = None,
        mask_rle: str | dict[str, Any] | None = None,
        scale_3d: list[float] | None = None,
        camera_pose: dict[str, Any] | None = None,
        init_pose_world: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Refine object pose from single-frame visual evidence.

        If a backend module is configured, this function will call it and
        normalize the result; otherwise it returns a fallback pose (the init pose).
        """
        init_translation, init_orientation = _extract_init_pose(init_pose_world)
        translation, orientation = init_translation, init_orientation
        score = 0.85
        accepted = True
        metadata: dict[str, Any] = {
            "backend": "gotrack_fallback",
            "object_id": object_id,
            "frame_idx": int(frame_idx),
        }

        if init_pose_world is None:
            score = 0.35
            logger.warning("gotrack_refine_pose received no init_pose_world for %s@%s", object_id, frame_idx)

        if not image_b64:
            score *= 0.8
            logger.debug("gotrack_refine_pose received empty image_b64 for %s@%s", object_id, frame_idx)

        resolved_mesh_path = mesh_path
        if mesh_file_id:
            try:
                resolved_mesh_path = str(file_svc.resolve(mesh_file_id))
            except Exception:
                score *= 0.6
                logger.warning(
                    "gotrack_refine_pose failed to resolve mesh_file_id=%s for %s@%s",
                    mesh_file_id,
                    object_id,
                    frame_idx,
                )
                resolved_mesh_path = mesh_path

        if not resolved_mesh_path:
            score *= 0.8
            logger.debug("gotrack_refine_pose received no mesh_path for %s@%s", object_id, frame_idx)
        else:
            mesh_file = Path(resolved_mesh_path)
            if not mesh_file.exists():
                score *= 0.6
                logger.warning(
                    "gotrack_refine_pose missing mesh_path=%s for %s@%s",
                    resolved_mesh_path,
                    object_id,
                    frame_idx,
                )

        if not _to_float_list(scale_3d, 3):
            scale_3d = [1.0, 1.0, 1.0]

        if backend_runner is not None and enabled:
            try:
                image_bytes = _decode_image_bytes(image_b64)
                out = backend_runner(
                    image_b64=image_b64,
                    image_bytes=image_bytes,
                    object_id=object_id,
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    track_direction=track_direction,
                    anchor_frame_idx=anchor_frame_idx,
                    mesh_path=resolved_mesh_path,
                    bbox_xyxy=bbox_xyxy,
                    mask_rle=mask_rle,
                    scale_3d=scale_3d,
                    camera_pose=camera_pose,
                    init_pose_world=init_pose_world,
                )
                translation, orientation, score, accepted, md = _normalize_backend_pose_output(
                    out, init_translation, init_orientation
                )
                metadata.update({"backend": "gotrack_backend", "backend_module": backend_module})
                metadata.update(md)
            except Exception:
                logger.exception(
                    "GoTrack backend failed for object=%s frame=%d; fallback to passthrough.",
                    object_id,
                    frame_idx,
                )
                if strict:
                    raise
                # Keep current fallback metadata/score.
                metadata["backend"] = "gotrack_fallback"
        else:
            if not enabled:
                logger.debug("Gotrack disabled: returning passthrough pose.")
            if backend_runner is None:
                logger.debug("Gotrack backend not configured: using fallback pose.")

        return {
            "translation_world": translation,
            "orientation_quat": orientation,
            "score": float(score),
            "accepted": bool(accepted),
            "metadata": dict(metadata, scale_3d=scale_3d),
        }

    @mcp.tool()
    def gotrack_estimate_pose(
        *,
        object_id: str,
        camera_intrinsics: dict[str, Any],
        image_path: str | None = None,
        image_file_id: str | None = None,
        mesh_path: str | None = None,
        mesh_file_id: str | None = None,
        mesh_scale_to_mm: float = 1.0,
        run_id: str | None = None,
        debug_visualizations: bool | None = None,
        text_prompt: str | None = None,
        use_template_cache: bool | None = None,
        crop_rel_pad: float | None = None,
        cnos_min_box_size: float | None = None,
        num_iterations_refinement: int | None = None,
        onboarding_preset: str | None = None,
        skip_refinement: bool = False,
    ) -> dict[str, Any]:
        """
        Estimate one object's 6D pose from one RGB image and one PLY model.

        This tool runs the official GoTrack pose-estimation script:
        CNOS detects the target, FoundPose estimates a coarse pose, and GoTrack
        refines it. It writes a temporary BOP-style project internally and
        returns parsed refined/coarse poses plus file_ids for generated outputs.

        Required inputs:
          - object_id: caller-facing object label.
          - image_file_id or image_path: RGB image.
          - mesh_file_id or mesh_path: PLY object model.
          - camera_intrinsics: {fx, fy, cx, cy, width, height, depth_scale?}
            or {K: [9 values] / 3x3, width, height, depth_scale?}.

        PLY files are assumed to be in millimeters. If the PLY is in meters,
        pass mesh_scale_to_mm=1000.0.

        Set debug_visualizations=true to ask GoTrack to save debug PNG outputs
        such as processed detections, FoundPose visualization, and GoTrack
        refinement visualization. This makes the run slower and can produce
        larger artifacts.

        Set text_prompt to override the GroundedSAM detection prompt when the
        installed GoTrack CNOS config supports text prompts.

        use_template_cache controls reuse of model templates/object
        representations. It defaults to the service setting.

        crop_rel_pad overrides the crop padding for CNOS, FoundPose, and
        GoTrack. Larger values keep more context in crops.

        cnos_min_box_size overrides the CNOS noisy-detection bbox threshold.

        num_iterations_refinement overrides the number of GoTrack refinement
        iterations for this call.

        onboarding_preset controls first-time PLY onboarding speed/quality:
        quality uses the upstream defaults, balanced reduces template and
        representation generation cost, and fast is more aggressive.

        Set skip_refinement=true to make selected_pose use the FoundPose
        coarse pose instead of the GoTrack refined pose. The current
        implementation still runs the upstream script; this option controls
        which pose is returned as primary.
        """
        if not enabled:
            raise RuntimeError("GoTrack service is disabled; set [services.gotrack].enabled = true.")
        if not object_id:
            raise ValueError("object_id is required.")
        image = _resolve_input_file(path_value=image_path, file_id=image_file_id, label="image")
        mesh = _resolve_input_file(path_value=mesh_path, file_id=mesh_file_id, label="mesh")

        result = pipeline_runner.run(
            object_id=str(object_id),
            image_path=image,
            mesh_path=mesh,
            camera_intrinsics=camera_intrinsics,
            mesh_scale_to_mm=float(mesh_scale_to_mm),
            run_id=run_id,
            debug_visualizations=debug_visualizations,
            text_prompt=text_prompt,
            use_template_cache=use_template_cache,
            crop_rel_pad=crop_rel_pad,
            cnos_min_box_size=cnos_min_box_size,
            num_iterations_refinement=num_iterations_refinement,
            onboarding_preset=onboarding_preset,
            skip_refinement=bool(skip_refinement),
        )

        artifact_file_ids: dict[str, str] = {}
        for artifact_name, path_value in result.get("result_paths", {}).items():
            if not path_value:
                continue
            path = Path(path_value)
            if path.is_file():
                artifact_file_ids[artifact_name] = file_svc.save_output(path, subdir="gotrack")
        result["artifact_file_ids"] = artifact_file_ids
        return result

    @mcp.tool()
    def gotrack_info() -> dict[str, Any]:
        """Return configuration and status of gotrack service."""
        resolved_fastsam = discover_fastsam_checkpoint(fastsam_checkpoint_path, repo_dir=repo_dir)
        payload = {
            "backend": "gotrack-fallback" if backend_runner is None else "gotrack-backend",
            "pipeline_backend": "scripts.inference_pose_estimation",
            "enabled": bool(enabled),
            "storage_dir": storage_dir,
            "max_upload_mb": int(max_upload_mb),
            "repo_dir": repo_dir,
            "repo_dir_exists": Path(repo_dir).expanduser().is_dir() if repo_dir else False,
            "checkpoint_path": checkpoint_path,
            "checkpoint_exists": Path(checkpoint_path).expanduser().is_file() if checkpoint_path else False,
            "python_bin": python_bin,
            "output_dir": output_dir,
            "fastsam_checkpoint_path": resolved_fastsam,
            "fastsam_checkpoint_exists": Path(resolved_fastsam).expanduser().is_file() if resolved_fastsam else False,
            "torch_home": torch_home,
            "timeout_sec": int(timeout_sec),
            "backend_module": backend_module,
            "backend_class": backend_class,
            "backend_function": backend_function,
        }
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    queue_runtime = QueuedServiceRuntime(
        service_id="services.gotrack",
        jobs=JobManager(state_dir=job_state_dir),
        operations={
            "gotrack_refine_pose": gotrack_refine_pose,
            "gotrack_estimate_pose": gotrack_estimate_pose,
        },
        job_poll_interval=job_poll_interval,
        job_lease_seconds=job_lease_seconds,
    )

    return mcp


def parse_args() -> argparse.Namespace:
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config", default=None)
    _pre_args, _ = _pre.parse_known_args()
    from zaiwu.services.common.config import load_service_config
    from zaiwu.platform.model_paths import resolve_path_setting

    cfg = load_service_config(_pre_args.config, "gotrack")

    parser = argparse.ArgumentParser(
        description="GoTrack MCP server for pose estimation and legacy pose refinement."
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="TOML config file path (default: ~/.zaiwu/config.toml, section [gotrack]).",
    )
    parser.add_argument(
        "--enabled",
        type=_to_bool,
        default=False,
        help="Whether the gotrack service is enabled (default: False).",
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
        "--repo-dir",
        type=str,
        default=None,
        help="Path to the cloned official GoTrack repository.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Path to the official GoTrack checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device for GoTrack inference (default: cuda).",
    )
    parser.add_argument(
        "--num-iterations-test",
        type=int,
        default=5,
        help="Number of GoTrack refinement iterations per frame (default: 5).",
    )
    parser.add_argument(
        "--crop-rel-pad",
        type=float,
        default=0.1,
        help="Relative padding used by GoTrack crop generation (default: 0.1).",
    )
    parser.add_argument(
        "--crop-size",
        type=str,
        default="280,280",
        help="Crop size as 'W,H' for GoTrack preprocessing (default: 280,280).",
    )
    parser.add_argument(
        "--background-type",
        type=str,
        default="gray",
        help="Background type for GoTrack template rendering (default: gray).",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.2,
        help="Acceptance threshold for GoTrack pose scores (default: 0.2).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Cache directory for GoTrack meshes, torch hub assets, and outputs.",
    )
    parser.add_argument(
        "--python-bin",
        type=str,
        default=None,
        help="Python executable used to run scripts.inference_pose_estimation (default: service Python).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/zaiwu/runs/gotrack",
        help="Directory for per-call GoTrack pipeline projects and logs.",
    )
    parser.add_argument(
        "--fastsam-checkpoint-path",
        type=str,
        default=None,
        help="Path to FastSAM-x.pt used by the CNOS stage.",
    )
    parser.add_argument(
        "--torch-home",
        type=str,
        default=None,
        help="TORCH_HOME for DINOv2 and torch hub assets (default: <output-dir>/torch).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=7200,
        help="Timeout for the full pose pipeline subprocess in seconds.",
    )
    parser.add_argument(
        "--debug",
        type=_to_bool,
        default=False,
        help="Enable GoTrack debug/visualization mode (default: False).",
    )
    parser.add_argument(
        "--template-cache-enabled",
        type=_to_bool,
        default=True,
        help="Reuse GoTrack templates/object representations for identical meshes (default: True).",
    )
    parser.add_argument(
        "--template-cache-dir",
        type=str,
        default=None,
        help="Directory for reusable GoTrack template/object representation cache.",
    )
    parser.add_argument(
        "--backend-module",
        type=str,
        default=None,
        help="Import path of a GoTrack backend module, e.g. gotrack_adapter.impl.",
    )
    parser.add_argument(
        "--backend-class",
        type=str,
        default=None,
        help="Class in backend module; instantiated and expected to expose refine_pose(...).",
    )
    parser.add_argument(
        "--backend-function",
        type=str,
        default="refine_pose",
        help="Callable name in backend module if backend-class not used (default: refine_pose).",
    )
    parser.add_argument(
        "--backend-kwargs",
        type=str,
        default="{}",
        help="JSON object passed as kwargs when instantiating backend-class.",
    )
    parser.add_argument(
        "--strict",
        type=_to_bool,
        default=False,
        help="Whether backend failures should hard-fail the call (default: False).",
    )
    parser.add_argument(
        "--venv",
        type=str,
        default=None,
        help="Path to a virtual environment to use for this service (used by zaiwu-unified).",
    )

    if cfg:
        parser.set_defaults(**cfg)
    args, _ = parser.parse_known_args()
    args.repo_dir = resolve_path_setting("gotrack", "repo_dir", args.repo_dir, config_path=args.config)
    args.checkpoint_path = resolve_path_setting(
        "gotrack",
        "checkpoint_path",
        args.checkpoint_path,
        config_path=args.config,
    )
    if args.fastsam_checkpoint_path:
        args.fastsam_checkpoint_path = str(Path(args.fastsam_checkpoint_path).expanduser())
    if args.python_bin:
        args.python_bin = str(Path(args.python_bin).expanduser())
    if args.output_dir:
        args.output_dir = str(Path(args.output_dir).expanduser())
    if args.torch_home:
        args.torch_home = str(Path(args.torch_home).expanduser())
    if args.template_cache_dir:
        args.template_cache_dir = str(Path(args.template_cache_dir).expanduser())
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp_server = create_mcp_server(
        enabled=args.enabled,
        port=args.port,
        host=args.host,
        storage_dir=args.storage_dir,
        max_upload_mb=args.max_upload_mb,
        repo_dir=args.repo_dir,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
        num_iterations_test=args.num_iterations_test,
        crop_rel_pad=args.crop_rel_pad,
        crop_size=args.crop_size,
        background_type=args.background_type,
        score_threshold=args.score_threshold,
        cache_dir=args.cache_dir,
        python_bin=args.python_bin,
        output_dir=args.output_dir,
        fastsam_checkpoint_path=args.fastsam_checkpoint_path,
        torch_home=args.torch_home,
        timeout_sec=args.timeout_sec,
        debug=args.debug,
        template_cache_enabled=args.template_cache_enabled,
        template_cache_dir=args.template_cache_dir,
        backend_module=args.backend_module,
        backend_class=args.backend_class,
        backend_function=args.backend_function,
        backend_kwargs_json=args.backend_kwargs,
        strict=args.strict,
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
