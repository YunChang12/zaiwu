from __future__ import annotations

import hashlib
import importlib
import io
import logging
import math
import os
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFont
import torch
import trimesh

logger = logging.getLogger(__name__)


def _ensure_pillow_getsize_compat() -> None:
    """Patch Pillow>=10 font objects so older GoTrack helpers still work."""
    font_types = []
    free_type = getattr(ImageFont, "FreeTypeFont", None)
    if free_type is not None:
        font_types.append(free_type)
    image_font = getattr(ImageFont, "ImageFont", None)
    if image_font is not None:
        font_types.append(image_font)

    for font_type in font_types:
        if hasattr(font_type, "getsize"):
            continue

        def _getsize(self: Any, text: str, *args: Any, **kwargs: Any) -> tuple[int, int]:
            if hasattr(self, "getbbox"):
                left, top, right, bottom = self.getbbox(text, *args, **kwargs)
                return int(right - left), int(bottom - top)
            mask = self.getmask(text, *args, **kwargs)
            return int(mask.size[0]), int(mask.size[1])

        setattr(font_type, "getsize", _getsize)


def _normalize_quat(quat: list[float]) -> list[float]:
    if len(quat) != 4:
        return [0.0, 0.0, 0.0, 1.0]
    norm = math.sqrt(sum(v * v for v in quat))
    if norm <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [float(v) / norm for v in quat]


def _quat_from_matrix(matrix: np.ndarray) -> list[float]:
    m00, m01, m02 = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])
    m10, m11, m12 = float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2])
    m20, m21, m22 = float(matrix[2, 0]), float(matrix[2, 1]), float(matrix[2, 2])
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


def _matrix_from_quat(quat_xyzw: list[float]) -> np.ndarray:
    x, y, z, w = _normalize_quat(quat_xyzw)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def _float_list(values: Any, size: int) -> list[float] | None:
    if not isinstance(values, list) or len(values) < size:
        return None
    try:
        parsed = [float(v) for v in values[:size]]
    except (TypeError, ValueError):
        return None
    return parsed if len(parsed) == size else None


def _project_rotation_matrix(matrix: np.ndarray) -> np.ndarray:
    """Project a nearly-rotation matrix onto SO(3)."""
    u, _, vh = np.linalg.svd(matrix.astype(np.float64), full_matrices=False)
    rot = u @ vh
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vh
    return rot.astype(np.float32)


def _normalize_se3_matrix(matrix: np.ndarray) -> np.ndarray:
    out = np.asarray(matrix, dtype=np.float32).copy()
    if out.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform, got {out.shape!r}")
    out[:3, :3] = _project_rotation_matrix(out[:3, :3])
    out[3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return out


def _parse_pose_matrix(pose: dict[str, Any] | None, matrix_key: str) -> np.ndarray | None:
    if not isinstance(pose, dict):
        return None
    matrix = pose.get(matrix_key)
    if (
        isinstance(matrix, list)
        and len(matrix) == 4
        and all(isinstance(row, list) and len(row) == 4 for row in matrix)
    ):
        try:
            arr = np.asarray(matrix, dtype=np.float32)
        except (TypeError, ValueError):
            return None
        return _normalize_se3_matrix(arr)
    return None


def _matrix_from_pose(pose: dict[str, Any] | None) -> np.ndarray:
    for key in ("T_world_from_model", "pose_matrix", "matrix"):
        found = _parse_pose_matrix(pose, key)
        if found is not None:
            return found

    out = np.eye(4, dtype=np.float32)
    if not isinstance(pose, dict):
        return out

    translation = _float_list(pose.get("translation_world"), 3) or [0.0, 0.0, 0.0]
    rotation = pose.get("rotation_matrix")
    if isinstance(rotation, list) and len(rotation) == 3 and all(isinstance(row, list) and len(row) == 3 for row in rotation):
        out[:3, :3] = _project_rotation_matrix(np.asarray(rotation, dtype=np.float32))
    else:
        quat = _float_list(pose.get("orientation_quat"), 4) or [0.0, 0.0, 0.0, 1.0]
        out[:3, :3] = _matrix_from_quat(quat)
    out[:3, 3] = np.asarray(translation, dtype=np.float32)
    return out


def _image_tensor_from_bytes(image_bytes: bytes) -> tuple[torch.Tensor, int, int]:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    width, height = image.size
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr), width, height


def _image_array_from_bytes(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def _compose_mesh(scene_or_mesh: Any) -> trimesh.Trimesh:
    if isinstance(scene_or_mesh, trimesh.Trimesh):
        return scene_or_mesh.copy()
    if isinstance(scene_or_mesh, trimesh.Scene):
        geometries = [g.copy() for g in scene_or_mesh.geometry.values() if hasattr(g, "vertices")]
        if not geometries:
            raise ValueError("Mesh scene contains no geometries.")
        return trimesh.util.concatenate(geometries)
    raise TypeError(f"Unsupported mesh type: {type(scene_or_mesh)!r}")


@dataclass
class _PreparedMesh:
    model_tpath: str
    vertices_m: np.ndarray


class GoTrackRefinerBackend:
    """Thin adapter that turns single-frame MCP inputs into GoTrack inputs."""

    def __init__(
        self,
        *,
        repo_dir: str,
        checkpoint_path: str,
        device: str = "cuda",
        num_iterations_test: int = 5,
        crop_rel_pad: float = 0.1,
        crop_size: list[int] | tuple[int, int] = (280, 280),
        background_type: str = "gray",
        score_threshold: float = 0.2,
        cache_dir: str | None = None,
        debug: bool = False,
    ) -> None:
        self.repo_dir = str(Path(repo_dir).expanduser().resolve())
        self.checkpoint_path = str(Path(checkpoint_path).expanduser().resolve())
        self.device = device
        self.num_iterations_test = int(num_iterations_test)
        self.crop_rel_pad = float(crop_rel_pad)
        self.crop_size = tuple(int(v) for v in crop_size[:2]) if isinstance(crop_size, (list, tuple)) else (280, 280)
        self.background_type = str(background_type)
        self.score_threshold = float(score_threshold)
        self.debug = bool(debug)
        self.cache_dir = str(Path(cache_dir or (Path(tempfile.gettempdir()) / "zaiwu_gotrack")).expanduser().resolve())
        self._lock = threading.Lock()
        self._initialized = False
        self._mesh_cache: dict[str, _PreparedMesh] = {}
        self._symbols: dict[str, Any] = {}
        self._model: Any = None
        self._result_dir = Path(self.cache_dir) / "results"
        self._result_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_repo_on_path(self) -> None:
        repo = Path(self.repo_dir)
        if not repo.exists():
            raise FileNotFoundError(f"GoTrack repo_dir does not exist: {repo}")
        paths = [
            repo,
            repo / "external" / "bop_toolkit",
            repo / "external" / "dinov2",
        ]
        for path in reversed([str(p) for p in paths]):
            if path not in sys.path:
                sys.path.insert(0, path)

    def _initialize(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
            _ensure_pillow_getsize_compat()
            self._ensure_repo_on_path()
            os.environ.setdefault("TORCH_HOME", str(Path(self.cache_dir) / "torch"))

            model_cfg = importlib.import_module("model.config")
            model_mod = importlib.import_module("model.gotrack")
            data_util = importlib.import_module("utils.data_util")
            misc = importlib.import_module("utils.misc")
            net_util = importlib.import_module("utils.net_util")
            poser_util = importlib.import_module("utils.poser_util")
            renderer_builder = importlib.import_module("utils.renderer_builder")
            structs = importlib.import_module("utils.structs")
            crop_generation = importlib.import_module("utils.crop_generation")

            opts = model_cfg.GoTrackOpts(
                num_iterations_test=self.num_iterations_test,
                crop_size=self.crop_size,
                crop_rel_pad=self.crop_rel_pad,
                background_type=self.background_type,
                pnp_opts=model_cfg.PnPOpts(),
                debug=self.debug,
            )
            dinov2_repo = Path(self.repo_dir) / "external" / "dinov2"
            original_torch_hub_load = torch.hub.load

            def _torch_hub_load(repo_or_dir: str | os.PathLike[str], model: str, *args: Any, **kwargs: Any) -> Any:
                repo_str = str(repo_or_dir)
                if repo_str.rstrip("/") == "facebookresearch/dinov2" and dinov2_repo.exists():
                    local_kwargs = dict(kwargs)
                    local_kwargs["source"] = "local"
                    return original_torch_hub_load(str(dinov2_repo), model, *args, **local_kwargs)
                return original_torch_hub_load(repo_or_dir, model, *args, **kwargs)

            torch.hub.load = _torch_hub_load
            try:
                model = model_mod.GoTrack(opts=opts, result_dir=self._result_dir, result_file_name="gotrack_mcp")
                net_util.load_checkpoint(
                    model=model,
                    checkpoint_path=self.checkpoint_path,
                    checkpoint_key="model_state_dict",
                    prefix="models.1.",
                )
            finally:
                torch.hub.load = original_torch_hub_load
            model = model.to(self.device)
            model.eval()

            self._symbols = {
                "crop_generation": crop_generation,
                "data_util": data_util,
                "misc": misc,
                "poser_util": poser_util,
                "renderer_builder": renderer_builder,
                "structs": structs,
                "torch": torch,
            }
            self._model = model
            self._initialized = True
            logger.info("Initialized GoTrack backend from repo=%s checkpoint=%s", self.repo_dir, self.checkpoint_path)

    def _mesh_cache_key(self, mesh_path: str, scale_3d: list[float]) -> str:
        mesh_file = Path(mesh_path).expanduser().resolve()
        stat = mesh_file.stat()
        raw = f"{mesh_file}:{stat.st_mtime_ns}:{stat.st_size}:{','.join(str(v) for v in scale_3d)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    def _prepare_mesh(self, mesh_path: str, scale_3d: list[float]) -> _PreparedMesh:
        cache_key = self._mesh_cache_key(mesh_path, scale_3d)
        cached = self._mesh_cache.get(cache_key)
        if cached is not None:
            return cached

        mesh_loaded = trimesh.load(mesh_path, force=None, process=False)
        mesh_m = _compose_mesh(mesh_loaded)
        mesh_m = mesh_m.copy()
        mesh_m.apply_scale(np.asarray(scale_3d, dtype=np.float64))
        vertices_m = np.asarray(mesh_m.vertices, dtype=np.float32).copy()

        out_dir = Path(self.cache_dir) / "meshes" / cache_key
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / "obj_000001.ply"
        mesh_m.export(model_path)

        prepared = _PreparedMesh(model_tpath=str(model_path).replace("000001", "{obj_id:06d}"), vertices_m=vertices_m)
        self._mesh_cache[cache_key] = prepared
        return prepared

    def _parse_camera_pose(
        self,
        camera_pose: dict[str, Any] | None,
        width: int,
        height: int,
    ) -> Any:
        structs = self._symbols["structs"]
        pose = camera_pose or {}

        intrinsics = pose.get("intrinsics") if isinstance(pose.get("intrinsics"), dict) else pose
        fx = float(intrinsics.get("fx", max(width, height) * 0.8))
        fy = float(intrinsics.get("fy", fx))
        cx = float(intrinsics.get("cx", width / 2.0))
        cy = float(intrinsics.get("cy", height / 2.0))
        width = int(intrinsics.get("W", intrinsics.get("width", width)))
        height = int(intrinsics.get("H", intrinsics.get("height", height)))

        T_world_from_cam = None
        if isinstance(pose, dict):
            for key in ("T_world_from_cam", "camera_to_world", "c2w", "pose"):
                found = _parse_pose_matrix(pose, key)
                if found is not None:
                    T_world_from_cam = found
                    break
            if T_world_from_cam is None:
                found = _parse_pose_matrix(pose, "T_cam_from_world")
                if found is not None:
                    T_world_from_cam = np.linalg.inv(found)
        if T_world_from_cam is None:
            T_world_from_cam = np.eye(4, dtype=np.float32)
        T_world_from_cam = _normalize_se3_matrix(T_world_from_cam)

        return structs.PinholePlaneCameraModel(
            width=width,
            height=height,
            f=(fx, fy),
            c=(cx, cy),
            T_world_from_eye=T_world_from_cam,
        )

    def _build_bbox_guided_forward_inputs(
        self,
        *,
        image_rgb_u8: np.ndarray,
        camera: Any,
        T_world_from_model_init: np.ndarray,
        T_cam_from_model_init: np.ndarray,
        bbox_xyxy: list[float],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        crop_generation = self._symbols["crop_generation"]
        misc = self._symbols["misc"]
        poser_util = self._symbols["poser_util"]
        structs = self._symbols["structs"]

        crop_detections = crop_generation.batch_cropping_from_bbox(
            source_images=np.expand_dims(image_rgb_u8, axis=0),
            source_cameras=[camera],
            source_xyxy_bboxes=np.asarray([bbox_xyxy], dtype=np.float32),
            crop_size=self.crop_size,
            crop_rel_pad=self.crop_rel_pad,
        )
        crop_cameras = crop_detections.cameras
        Ts_crop_cam_from_orig_cam = torch.from_numpy(
            poser_util.get_T_crop_cam_from_orig_cam(
                crop_cameras=crop_cameras,
                orig_cameras=[camera],
            )
        ).float()
        Ts_world_from_cam = poser_util.get_Ts_world_from_cam([camera]).float()

        init_pose_cam = torch.from_numpy(T_cam_from_model_init[None, ...]).float()
        init_pose_world = torch.from_numpy(T_world_from_model_init[None, ...]).float()
        init_pose_crop = Ts_crop_cam_from_orig_cam @ init_pose_cam

        background = [0.5, 0.5, 0.5] if self.background_type == "gray" else None
        templates = poser_util.batch_object_render_pinhole(
            obj_ids=[1],
            Ts_cam_from_model=np.asarray(init_pose_crop.numpy(), dtype=np.float32),
            cameras=crop_cameras,
            renderer=self._model.renderer,
            ssaa_factor=float(self._model.opts.ssaa_factor),
            background=background,
        )

        gotrack_inputs = structs.Collection()
        gotrack_inputs.init_poses_cam_from_model = init_pose_cam
        gotrack_inputs.init_poses_world_from_model = init_pose_world
        gotrack_inputs.templates = templates
        gotrack_inputs.crop_rgbs = crop_detections.rgbs.float()
        gotrack_inputs.init_poses_crop_cam_from_model = init_pose_crop
        crop_cam_intrinsics = [misc.get_intrinsic_matrix(cam_model) for cam_model in crop_cameras]
        gotrack_inputs.crop_cam_intrinsics = torch.from_numpy(np.stack(crop_cam_intrinsics)).float()

        inputs = {
            "images": structs.Collection(),
            "objects": structs.Collection(),
            "gotrack_inputs": gotrack_inputs,
            "crop_cameras": crop_cameras,
            "Ts_crop_cam_from_orig_cam": Ts_crop_cam_from_orig_cam,
            "Ts_world_from_cam": Ts_world_from_cam,
            "orig_cameras": [camera],
            "orig_rgbs": torch.from_numpy(np.transpose(image_rgb_u8.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]).float(),
        }
        inputs["images"].bitmaps = inputs["orig_rgbs"]
        inputs["images"].cameras = [camera]
        inputs["images"].scene_ids = torch.tensor([0], dtype=torch.int32)
        inputs["images"].im_ids = torch.tensor([0], dtype=torch.int32)
        inputs["images"].times = torch.tensor([0.0], dtype=torch.float32)

        inputs["objects"].labels = torch.tensor([1], dtype=torch.int64)
        inputs["objects"].frame_ids = torch.tensor([0], dtype=torch.int32)
        inputs["objects"].poses_world_from_model = init_pose_world
        inputs["objects"].poses_cam_from_model = init_pose_cam
        inputs["objects"].pose_scores = torch.tensor([1.0], dtype=torch.float32)
        return inputs, {"crop_cameras": crop_cameras}

    def _run_forward_pipeline(
        self,
        *,
        inputs: dict[str, Any],
        frame_idx: int,
        obj_ids: list[int],
        object_vertices: list[np.ndarray],
        use_bbox_bootstrap: bool,
    ) -> dict[str, Any]:
        data_util = self._symbols["data_util"]
        structs = self._symbols["structs"]

        outputs: dict[str, Any] = {
            "objects": structs.Collection(),
            "num_iters": int(self.num_iterations_test),
            "run_time": 0.0,
        }
        pred_objects = inputs["objects"]
        if use_bbox_bootstrap:
            forward_inputs = data_util.prepare_inputs(inputs)
        else:
            processed_inputs = data_util.process_inputs(
                inputs=inputs,
                crop_size=self.crop_size,
                crop_rel_pad=self.crop_rel_pad,
                cropping_type=self._model.opts.cropping_type,
                ssaa_factor=self._model.opts.ssaa_factor,
                object_vertices=object_vertices,
                obj_ids=obj_ids,
                renderer=self._model.renderer,
                background_type=self.background_type,
            )
            inputs = processed_inputs
            pred_objects = inputs["objects"]
            forward_inputs = data_util.prepare_inputs(inputs)

        total_forward_time = 0.0
        total_pnp_time = 0.0
        for iter_idx in range(int(self.num_iterations_test)):
            forward_outputs = self._model.compute_flow(forward_inputs)
            total_forward_time += float(forward_outputs["run_time"])

            (
                pred_poses_world_from_model,
                _pred_poses_crop_cam_from_model,
                pred_poses_orig_cam_from_model,
                pred_scores,
                _pred_pose_fitting_tiles,
                pnp_time,
            ) = self._model.compute_poses_from_flows(forward_inputs, forward_outputs)
            total_pnp_time += float(pnp_time)

            pred_objects = pred_objects.clone() if hasattr(pred_objects, "clone") else pred_objects
            pred_objects.poses_cam_from_model = pred_poses_orig_cam_from_model.cpu()
            pred_objects.poses_world_from_model = pred_poses_world_from_model.cpu()
            pred_objects.pose_scores = pred_scores.cpu()

            if iter_idx < int(self.num_iterations_test) - 1:
                inputs["objects"] = pred_objects
                inputs = data_util.process_inputs(
                    inputs=inputs,
                    crop_size=self.crop_size,
                    crop_rel_pad=self.crop_rel_pad,
                    cropping_type=self._model.opts.cropping_type,
                    ssaa_factor=self._model.opts.ssaa_factor,
                    object_vertices=object_vertices,
                    obj_ids=obj_ids,
                    renderer=self._model.renderer,
                    background_type=self.background_type,
                )
                forward_inputs = data_util.prepare_inputs(inputs)

        outputs["objects"] = pred_objects
        outputs["run_time"] = total_forward_time + total_pnp_time
        return outputs

    def refine_pose(
        self,
        *,
        image_b64: str | None = None,
        image_bytes: bytes | None = None,
        object_id: str,
        frame_idx: int,
        timestamp_sec: float = 0.0,
        track_direction: str = "forward",
        anchor_frame_idx: int | None = None,
        mesh_path: str | None = None,
        bbox_xyxy: list[float] | None = None,
        mask_rle: str | dict[str, Any] | None = None,
        scale_3d: list[float] | None = None,
        camera_pose: dict[str, Any] | None = None,
        init_pose_world: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        del image_b64, mask_rle
        self._initialize()
        if not image_bytes:
            raise ValueError("GoTrack backend requires image_bytes.")
        if not mesh_path:
            raise ValueError("GoTrack backend requires mesh_path.")
        if not Path(mesh_path).exists():
            raise FileNotFoundError(f"Mesh path does not exist: {mesh_path}")

        scale = [float(v) for v in (scale_3d or [1.0, 1.0, 1.0])[:3]]
        image_tensor, width, height = _image_tensor_from_bytes(image_bytes)
        image_rgb_u8 = _image_array_from_bytes(image_bytes)
        camera = self._parse_camera_pose(camera_pose, width=width, height=height)
        T_world_from_model_init = _matrix_from_pose(init_pose_world)
        T_world_from_cam = np.asarray(camera.T_world_from_eye, dtype=np.float32)
        T_cam_from_world = np.linalg.inv(T_world_from_cam)
        T_cam_from_model_init = T_cam_from_world @ T_world_from_model_init

        prepared_mesh = self._prepare_mesh(mesh_path, scale)
        renderer_builder = self._symbols["renderer_builder"]
        structs = self._symbols["structs"]

        renderer = renderer_builder.build(
            renderer_type=renderer_builder.RendererType.PYRENDER_RASTERIZER,
            model_path=prepared_mesh.model_tpath,
        )
        self._model.renderer = renderer
        self._model.object_vertices = {1: prepared_mesh.vertices_m}

        images = structs.Collection()
        images.bitmaps = image_tensor.unsqueeze(0).float()
        images.cameras = [camera]
        images.scene_ids = torch.tensor([0], dtype=torch.int32)
        images.im_ids = torch.tensor([int(frame_idx)], dtype=torch.int32)
        images.times = torch.tensor([float(timestamp_sec)], dtype=torch.float32)

        objects = structs.Collection()
        objects.labels = torch.tensor([1], dtype=torch.int64)
        objects.frame_ids = torch.tensor([0], dtype=torch.int32)
        objects.poses_world_from_model = torch.from_numpy(T_world_from_model_init[None, ...]).float()
        objects.poses_cam_from_model = torch.from_numpy(T_cam_from_model_init[None, ...]).float()
        objects.pose_scores = torch.tensor([1.0], dtype=torch.float32)

        bbox_bootstrap = (
            isinstance(bbox_xyxy, list)
            and len(bbox_xyxy) >= 4
            and float(bbox_xyxy[2]) > float(bbox_xyxy[0])
            and float(bbox_xyxy[3]) > float(bbox_xyxy[1])
        )
        if bbox_bootstrap:
            inputs, _meta = self._build_bbox_guided_forward_inputs(
                image_rgb_u8=image_rgb_u8,
                camera=camera,
                T_world_from_model_init=T_world_from_model_init,
                T_cam_from_model_init=T_cam_from_model_init,
                bbox_xyxy=[float(v) for v in bbox_xyxy[:4]],
            )
            inputs["images"].scene_ids = torch.tensor([0], dtype=torch.int32)
            inputs["images"].im_ids = torch.tensor([int(frame_idx)], dtype=torch.int32)
            inputs["images"].times = torch.tensor([float(timestamp_sec)], dtype=torch.float32)
        else:
            inputs = {"images": images, "objects": objects}

        with torch.inference_mode():
            outputs = self._run_forward_pipeline(
                inputs=inputs,
                frame_idx=int(frame_idx),
                obj_ids=[1],
                object_vertices=[prepared_mesh.vertices_m],
                use_bbox_bootstrap=bbox_bootstrap,
            )

        pred_objects = outputs["objects"]
        pred_matrix = np.asarray(pred_objects.poses_world_from_model[0].detach().cpu().numpy(), dtype=np.float32)
        score = float(pred_objects.pose_scores[0].detach().cpu().item())

        return {
            "translation_world": pred_matrix[:3, 3].astype(float).tolist(),
            "orientation_quat": _quat_from_matrix(pred_matrix[:3, :3]),
            "score": max(0.0, min(1.0, score)),
            "accepted": bool(score >= self.score_threshold),
            "metadata": {
                "backend_impl": "gotrack",
                "repo_dir": self.repo_dir,
                "checkpoint_path": self.checkpoint_path,
                "device": self.device,
                "num_iterations_test": self.num_iterations_test,
                "crop_size": list(self.crop_size),
                "crop_rel_pad": self.crop_rel_pad,
                "background_type": self.background_type,
                "object_id": object_id,
                "frame_idx": int(frame_idx),
                "track_direction": track_direction,
                "anchor_frame_idx": anchor_frame_idx,
            },
        }
