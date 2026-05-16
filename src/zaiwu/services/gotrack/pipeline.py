"""GoTrack pose-estimation pipeline wrapper.

This module prepares a minimal BOP-style single-image project and invokes the
official GoTrack ``scripts.inference_pose_estimation`` entrypoint. The MCP
server keeps this code separate from the older single-frame refinement adapter
so both tool contracts can coexist.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

PIPELINE_DATASET_NAME = "lmo"
PIPELINE_SCENE_ID = 2
PIPELINE_IMAGE_ID = 0
PIPELINE_OBJECT_ID = 8
PIPELINE_LMO_MODEL_OBJECT_IDS = (1, 5, 6, 8, 9, 10, 11, 12)
PIPELINE_RESULT_PREFIX = "CNOS-FoundPose-GoTrack-localization"
ONBOARDING_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "quality": {
        "gen_templates_opts": {},
        "gen_repre_opts": {},
    },
    "balanced": {
        "gen_templates_opts": {
            "min_num_viewpoints": 24,
            "num_inplane_rotations": 8,
            "ssaa_factor": 1.0,
        },
        "gen_repre_opts": {
            "cluster_num": 1024,
            "pca_max_samples_for_fitting": 30000,
        },
    },
    "fast": {
        "gen_templates_opts": {
            "min_num_viewpoints": 12,
            "num_inplane_rotations": 6,
            "ssaa_factor": 1.0,
            "max_num_triangles": 10000,
        },
        "gen_repre_opts": {
            "cluster_num": 512,
            "pca_max_samples_for_fitting": 15000,
        },
    },
}


def _as_finite_float(value: Any, name: str, *, positive: bool = False) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite.")
    if positive and parsed <= 0.0:
        raise ValueError(f"{name} must be > 0.")
    return parsed


def _as_positive_int(value: Any, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be > 0.")
    return parsed


def _as_nonnegative_int(value: Any, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0.")
    return parsed


def _normalize_bop_name(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")
    normalized = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", normalized):
        raise ValueError(f"{name} must contain only letters, digits, '_', '-' or '.'.")
    return normalized


def _normalize_object_ids(value: Any, *, internal_object_id: int) -> tuple[int, ...]:
    if value is None:
        value = PIPELINE_LMO_MODEL_OBJECT_IDS
    object_ids = tuple(_as_positive_int(obj_id, "model_object_ids item") for obj_id in value)
    if not object_ids:
        raise ValueError("model_object_ids must not be empty.")
    if internal_object_id not in object_ids:
        object_ids = (internal_object_id, *object_ids)
    return tuple(dict.fromkeys(object_ids))


def _flatten_camera_matrix(value: Any) -> list[float] | None:
    if value is None:
        return None
    if (
        isinstance(value, list)
        and len(value) == 3
        and all(isinstance(row, list) and len(row) == 3 for row in value)
    ):
        value = [item for row in value for item in row]
    if not isinstance(value, list) or len(value) != 9:
        raise ValueError("camera_intrinsics.K must be a 9-value list or a 3x3 matrix.")
    return [_as_finite_float(v, f"camera_intrinsics.K[{idx}]") for idx, v in enumerate(value)]


def normalize_camera_intrinsics(camera_intrinsics: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize camera intrinsics for BOP files."""
    if not isinstance(camera_intrinsics, dict):
        raise ValueError("camera_intrinsics is required and must be an object.")

    k_flat = _flatten_camera_matrix(camera_intrinsics.get("K", camera_intrinsics.get("cam_K")))
    if k_flat is not None:
        fx = _as_finite_float(k_flat[0], "camera_intrinsics.K[0]", positive=True)
        fy = _as_finite_float(k_flat[4], "camera_intrinsics.K[4]", positive=True)
        cx = _as_finite_float(k_flat[2], "camera_intrinsics.K[2]")
        cy = _as_finite_float(k_flat[5], "camera_intrinsics.K[5]")
    else:
        fx = _as_finite_float(camera_intrinsics.get("fx"), "camera_intrinsics.fx", positive=True)
        fy = _as_finite_float(camera_intrinsics.get("fy"), "camera_intrinsics.fy", positive=True)
        cx = _as_finite_float(camera_intrinsics.get("cx"), "camera_intrinsics.cx")
        cy = _as_finite_float(camera_intrinsics.get("cy"), "camera_intrinsics.cy")
        k_flat = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]

    width_value = camera_intrinsics.get("width", camera_intrinsics.get("W"))
    height_value = camera_intrinsics.get("height", camera_intrinsics.get("H"))
    width = _as_positive_int(width_value, "camera_intrinsics.width")
    height = _as_positive_int(height_value, "camera_intrinsics.height")
    depth_scale = _as_finite_float(camera_intrinsics.get("depth_scale", 1.0), "camera_intrinsics.depth_scale", positive=True)

    return {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "width": width,
        "height": height,
        "depth_scale": depth_scale,
        "K": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
    }


def _safe_run_component(value: str | None) -> str:
    raw = value or time.strftime("run-%Y%m%d-%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip(".-")
    return safe or "run"


def _hydra_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_key(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_onboarding_preset(value: str | None) -> str:
    preset = (value or "quality").strip().lower()
    if preset not in ONBOARDING_PRESETS:
        allowed = ", ".join(sorted(ONBOARDING_PRESETS))
        raise ValueError(f"onboarding_preset must be one of: {allowed}.")
    return preset


def _preset_overrides(preset: str) -> dict[str, dict[str, Any]]:
    normalized = normalize_onboarding_preset(preset)
    return {
        section: dict(values)
        for section, values in ONBOARDING_PRESETS[normalized].items()
        if values
    }


def select_pose(
    *,
    coarse_pose: dict[str, Any] | None,
    refined_pose: dict[str, Any] | None,
    skip_refinement: bool = False,
) -> tuple[dict[str, Any], str]:
    """Choose the pose clients should consume by default."""
    if skip_refinement:
        if coarse_pose is None:
            raise RuntimeError("skip_refinement=true but GoTrack did not produce a coarse pose.")
        return coarse_pose, "coarse"
    if refined_pose is not None:
        return refined_pose, "refined"
    if coarse_pose is not None:
        return coarse_pose, "coarse"
    raise RuntimeError("GoTrack did not produce a coarse or refined pose.")


def _safe_link_or_copy_dir(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(source, target, target_is_directory=True)
    except OSError:
        shutil.copytree(source, target)


def _copy_dir_contents(source: Path, target: Path) -> None:
    if not source.is_dir():
        return
    target.mkdir(parents=True, exist_ok=True)
    for child in source.iterdir():
        dest = target / child.name
        if child.is_dir():
            shutil.copytree(child, dest, dirs_exist_ok=True)
        elif child.is_file():
            shutil.copy2(child, dest)


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2), encoding="utf-8")


def _copy_image_as_bop_png(image_path: Path, target_path: Path) -> tuple[int, int]:
    from PIL import Image

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        rgb.save(target_path)
    return width, height


def _copy_or_scale_mesh(mesh_path: Path, target_path: Path, mesh_scale_to_mm: float) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if abs(mesh_scale_to_mm - 1.0) <= 1e-12:
        shutil.copy2(mesh_path, target_path)
        return
    try:
        import trimesh
    except Exception as exc:  # pragma: no cover - depends on optional runtime extras.
        raise RuntimeError(
            "mesh_scale_to_mm requires trimesh to scale the PLY; install the gotrack extra "
            "or pass a mesh that is already in millimeters with mesh_scale_to_mm=1.0."
        ) from exc
    mesh = trimesh.load(str(mesh_path), force=None, process=False)
    if hasattr(mesh, "geometry"):
        geometries = [geom.copy() for geom in mesh.geometry.values() if hasattr(geom, "vertices")]
        if not geometries:
            raise ValueError(f"Mesh scene contains no geometry: {mesh_path}")
        mesh = trimesh.util.concatenate(geometries)
    mesh = mesh.copy()
    mesh.apply_scale(float(mesh_scale_to_mm))
    mesh.export(str(target_path))


_PLY_SCALAR_TYPES: dict[str, tuple[str, int]] = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}


def _read_ply_vertices(ply_path: Path) -> list[tuple[float, float, float]]:
    """Read vertex positions from common ASCII/binary PLY files."""
    with ply_path.open("rb") as fh:
        first = fh.readline().decode("ascii", errors="replace").strip()
        if first != "ply":
            raise ValueError(f"Not a PLY file: {ply_path}")

        fmt: str | None = None
        vertex_count = 0
        vertex_properties: list[tuple[str, str]] = []
        current_element: str | None = None

        while True:
            raw_line = fh.readline()
            if not raw_line:
                raise ValueError(f"PLY header is missing end_header: {ply_path}")
            line = raw_line.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
            if not line or line.startswith("comment"):
                continue
            parts = line.split()
            if parts[0] == "format" and len(parts) >= 2:
                fmt = parts[1]
            elif parts[0] == "element" and len(parts) >= 3:
                current_element = parts[1]
                if current_element == "vertex":
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and current_element == "vertex":
                if len(parts) >= 5 and parts[1] == "list":
                    raise ValueError(f"PLY vertex list properties are not supported: {ply_path}")
                if len(parts) >= 3:
                    vertex_properties.append((parts[2], parts[1]))

        names = [name for name, _typ in vertex_properties]
        try:
            x_idx, y_idx, z_idx = names.index("x"), names.index("y"), names.index("z")
        except ValueError as exc:
            raise ValueError(f"PLY vertex properties must include x, y and z: {ply_path}") from exc

        vertices: list[tuple[float, float, float]] = []
        if fmt == "ascii":
            for _ in range(vertex_count):
                line = fh.readline().decode("ascii", errors="replace").strip()
                values = line.split()
                vertices.append((float(values[x_idx]), float(values[y_idx]), float(values[z_idx])))
        elif fmt in {"binary_little_endian", "binary_big_endian"}:
            endian = "<" if fmt == "binary_little_endian" else ">"
            try:
                record_fmt = endian + "".join(_PLY_SCALAR_TYPES[typ][0] for _name, typ in vertex_properties)
            except KeyError as exc:
                raise ValueError(f"Unsupported PLY vertex property type: {exc.args[0]}") from exc
            record_size = struct.calcsize(record_fmt)
            for _ in range(vertex_count):
                chunk = fh.read(record_size)
                if len(chunk) != record_size:
                    raise ValueError(f"PLY vertex data ended early: {ply_path}")
                values = struct.unpack(record_fmt, chunk)
                vertices.append((float(values[x_idx]), float(values[y_idx]), float(values[z_idx])))
        else:
            raise ValueError(f"Unsupported PLY format {fmt!r}: {ply_path}")

    if not vertices:
        raise ValueError(f"PLY file contains no vertices: {ply_path}")
    return vertices


def _model_info_from_vertices(vertices: list[tuple[float, float, float]]) -> dict[str, float]:
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    size_x = max_x - min_x
    size_y = max_y - min_y
    size_z = max_z - min_z
    diameter = math.sqrt(size_x * size_x + size_y * size_y + size_z * size_z)
    return {
        "diameter": float(diameter),
        "min_x": float(min_x),
        "min_y": float(min_y),
        "min_z": float(min_z),
        "size_x": float(size_x),
        "size_y": float(size_y),
        "size_z": float(size_z),
    }


def prepare_bop_project(
    *,
    project_dir: str | Path,
    image_path: str | Path,
    mesh_path: str | Path,
    camera_intrinsics: dict[str, Any],
    object_id: str,
    mesh_scale_to_mm: float = 1.0,
    dataset_name: str = PIPELINE_DATASET_NAME,
    scene_id: int = PIPELINE_SCENE_ID,
    image_id: int = PIPELINE_IMAGE_ID,
    internal_object_id: int = PIPELINE_OBJECT_ID,
    model_object_ids: tuple[int, ...] | list[int] | None = None,
) -> dict[str, Any]:
    """Create the minimal BOP project consumed by GoTrack's pipeline script."""
    project = Path(project_dir).expanduser().resolve()
    image = Path(image_path).expanduser().resolve()
    mesh = Path(mesh_path).expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(f"image_path does not exist or is not a file: {image}")
    if not mesh.is_file():
        raise FileNotFoundError(f"mesh_path does not exist or is not a file: {mesh}")
    scale = _as_finite_float(mesh_scale_to_mm, "mesh_scale_to_mm", positive=True)
    camera = normalize_camera_intrinsics(camera_intrinsics)
    bop_dataset_name = _normalize_bop_name(dataset_name, "dataset_name")
    bop_scene_id = _as_positive_int(scene_id, "scene_id")
    bop_image_id = _as_nonnegative_int(image_id, "image_id")
    bop_object_id = _as_positive_int(internal_object_id, "internal_object_id")
    if model_object_ids is None and bop_dataset_name != PIPELINE_DATASET_NAME:
        model_object_ids = (bop_object_id,)
    bop_model_object_ids = _normalize_object_ids(model_object_ids, internal_object_id=bop_object_id)

    dataset_dir = project / "bop_datasets" / bop_dataset_name
    scene_dir = dataset_dir / "test" / f"{bop_scene_id:06d}"
    rgb_path = scene_dir / "rgb" / f"{bop_image_id:06d}.png"
    model_path = dataset_dir / "models" / f"obj_{bop_object_id:06d}.ply"
    model_eval_path = dataset_dir / "models_eval" / f"obj_{bop_object_id:06d}.ply"

    image_width, image_height = _copy_image_as_bop_png(image, rgb_path)
    if image_width != camera["width"] or image_height != camera["height"]:
        logger.warning(
            "Image size %sx%s differs from camera_intrinsics %sx%s; using the explicit intrinsics.",
            image_width,
            image_height,
            camera["width"],
            camera["height"],
        )

    _copy_or_scale_mesh(mesh, model_path, scale)
    model_eval_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_path, model_eval_path)
    model_info = _model_info_from_vertices(_read_ply_vertices(model_path))
    models_info = {str(obj_id): dict(model_info) for obj_id in bop_model_object_ids}
    for obj_id in bop_model_object_ids:
        if obj_id == bop_object_id:
            continue
        shutil.copy2(model_path, dataset_dir / "models" / f"obj_{obj_id:06d}.ply")
        shutil.copy2(model_path, dataset_dir / "models_eval" / f"obj_{obj_id:06d}.ply")

    _write_json(
        dataset_dir / "camera.json",
        {
            "fx": camera["fx"],
            "fy": camera["fy"],
            "cx": camera["cx"],
            "cy": camera["cy"],
            "width": camera["width"],
            "height": camera["height"],
            "depth_scale": camera["depth_scale"],
        },
    )
    _write_json(dataset_dir / "models" / "models_info.json", models_info)
    _write_json(dataset_dir / "models_eval" / "models_info.json", models_info)
    _write_json(
        scene_dir / "scene_camera.json",
        {
            str(bop_image_id): {
                "cam_K": camera["K"],
                "depth_scale": camera["depth_scale"],
            }
        },
    )
    _write_json(scene_dir / "scene_gt.json", {str(bop_image_id): []})
    _write_json(scene_dir / "scene_gt_info.json", {str(bop_image_id): []})
    _write_json(
        dataset_dir / "test_targets_bop19.json",
        [
            {
                "scene_id": bop_scene_id,
                "im_id": bop_image_id,
                "obj_id": bop_object_id,
                "inst_count": 1,
            }
        ],
    )
    (dataset_dir / "dataset_info.md").write_text(
        f"# Generated GoTrack single-object dataset\n\n"
        f"User object_id: {object_id}\n"
        f"Dataset name: {bop_dataset_name}\n"
        f"Scene id: {bop_scene_id}\n"
        f"Image id: {bop_image_id}\n"
        f"Internal BOP object id: {bop_object_id}\n",
        encoding="utf-8",
    )

    return {
        "project_dir": str(project),
        "dataset_name": bop_dataset_name,
        "scene_id": bop_scene_id,
        "im_id": bop_image_id,
        "internal_object_id": bop_object_id,
        "model_object_ids": list(bop_model_object_ids),
        "object_id": object_id,
        "rgb_path": str(rgb_path),
        "model_path": str(model_path),
        "camera_intrinsics": camera,
        "mesh_scale_to_mm": scale,
        "models_info": models_info,
    }


def parse_bop_pose_csv(
    csv_path: str | Path,
    *,
    scene_id: int = PIPELINE_SCENE_ID,
    im_id: int = PIPELINE_IMAGE_ID,
    object_id: int = PIPELINE_OBJECT_ID,
) -> dict[str, Any] | None:
    """Parse the first matching BOP pose result row into structured matrices."""
    path = Path(csv_path).expanduser().resolve()
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if int(row["scene_id"]) != int(scene_id):
                continue
            if int(row["im_id"]) != int(im_id):
                continue
            if int(row["obj_id"]) != int(object_id):
                continue
            r_values = [float(v) for v in row["R"].split()]
            t_values = [float(v) for v in row["t"].split()]
            if len(r_values) != 9 or len(t_values) != 3:
                raise ValueError(f"Invalid pose row in {path}: {row}")
            rotation = [r_values[0:3], r_values[3:6], r_values[6:9]]
            transform = [
                [rotation[0][0], rotation[0][1], rotation[0][2], t_values[0]],
                [rotation[1][0], rotation[1][1], rotation[1][2], t_values[1]],
                [rotation[2][0], rotation[2][1], rotation[2][2], t_values[2]],
                [0.0, 0.0, 0.0, 1.0],
            ]
            return {
                "scene_id": int(row["scene_id"]),
                "im_id": int(row["im_id"]),
                "obj_id": int(row["obj_id"]),
                "score": float(row["score"]),
                "R": rotation,
                "t": t_values,
                "T_cam_from_model": transform,
                "time_sec": float(row.get("time") or 0.0),
            }
    return None


def discover_fastsam_checkpoint(
    explicit_path: str | None,
    *,
    repo_dir: str | None = None,
) -> str | None:
    """Resolve FastSAM-x.pt from config, env, repo-adjacent paths, or known local paths."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    env_path = os.environ.get("GOTRACK_FASTSAM_CHECKPOINT")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    if repo_dir:
        repo = Path(repo_dir).expanduser()
        candidates.extend(
            [
                repo / "checkpoints" / "FastSAM-x.pt",
                repo / "gotrack_project" / "checkpoints" / "FastSAM-x.pt",
                repo.parent / "gotrack_project" / "checkpoints" / "FastSAM-x.pt",
            ]
        )
    candidates.extend(
        [
            Path("/root/autodl-fs/gotrack_project/checkpoints/FastSAM-x.pt"),
            Path("/autodl-fs/data/gotrack_project/checkpoints/FastSAM-x.pt"),
            Path("/root/autodl-fs/gotrack_project_pipeline_single/checkpoints/FastSAM-x.pt"),
            Path("/autodl-fs/data/gotrack_project_pipeline_single/checkpoints/FastSAM-x.pt"),
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    return str(candidates[0]) if candidates else None


@dataclass
class GoTrackPosePipelineRunner:
    """Subprocess runner for ``scripts.inference_pose_estimation``."""

    repo_dir: str | None
    checkpoint_path: str | None
    python_bin: str | None = None
    fastsam_checkpoint_path: str | None = None
    output_dir: str = "/tmp/zaiwu/runs/gotrack"
    torch_home: str | None = None
    timeout_sec: int = 7200
    num_workers: int = 0
    num_iterations_refinement: int = 1
    debug: bool = True
    template_cache_enabled: bool = True
    template_cache_dir: str | None = None

    def _runtime_paths(self) -> tuple[Path, Path, Path, str, Path]:
        if not self.repo_dir:
            raise RuntimeError("repo_dir is required for gotrack_estimate_pose.")
        if not self.checkpoint_path:
            raise RuntimeError("checkpoint_path is required for gotrack_estimate_pose.")

        repo = Path(self.repo_dir).expanduser().resolve()
        checkpoint = Path(self.checkpoint_path).expanduser().resolve()
        fastsam_raw = discover_fastsam_checkpoint(self.fastsam_checkpoint_path, repo_dir=str(repo))
        fastsam = Path(fastsam_raw).expanduser().resolve() if fastsam_raw else None
        python = self.python_bin or sys.executable
        out_root = Path(self.output_dir).expanduser().resolve()

        script_path = repo / "scripts" / "inference_pose_estimation.py"
        if not repo.is_dir():
            raise FileNotFoundError(f"GoTrack repo_dir does not exist: {repo}")
        if not script_path.is_file():
            raise FileNotFoundError(f"GoTrack inference script not found: {script_path}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"GoTrack checkpoint_path does not exist: {checkpoint}")
        if fastsam is None or not fastsam.is_file():
            raise FileNotFoundError(
                "FastSAM checkpoint was not found. Set fastsam_checkpoint_path to FastSAM-x.pt."
            )
        python_path = Path(python).expanduser()
        if not python_path.is_file() and shutil.which(python) is None:
            raise FileNotFoundError(f"python_bin does not exist and is not on PATH: {python}")
        return repo, checkpoint, fastsam, python, out_root

    def _template_cache_root(self, out_root: Path) -> Path:
        if self.template_cache_dir:
            return Path(self.template_cache_dir).expanduser().resolve()
        return out_root / "template_cache"

    def _template_cache_payload(self, *, repo: Path, prepared_model_path: Path, onboarding_preset: str) -> dict[str, Any]:
        onboarding_config = repo / "configs" / "model" / "onboarding.yaml"
        onboarding_text = onboarding_config.read_text(encoding="utf-8", errors="ignore") if onboarding_config.is_file() else ""
        payload = {
            "schema": 1,
            "backend": "scripts.inference_pose_estimation",
            "dataset_name": PIPELINE_DATASET_NAME,
            "internal_object_id": PIPELINE_OBJECT_ID,
            "model_sha256": _sha256_file(prepared_model_path),
            "onboarding_config_sha256": hashlib.sha256(onboarding_text.encode("utf-8")).hexdigest(),
        }
        preset = normalize_onboarding_preset(onboarding_preset)
        overrides = _preset_overrides(preset)
        if overrides:
            payload["onboarding_preset"] = preset
            payload["onboarding_overrides"] = overrides
        return payload

    def _expected_template_count(self, onboarding_preset: str) -> int:
        gen_opts = {
            "num_viewspheres": 1,
            "min_num_viewpoints": 57,
            "num_inplane_rotations": 14,
            "images_per_view": 1,
        }
        gen_opts.update(_preset_overrides(onboarding_preset).get("gen_templates_opts", {}))
        min_num_viewpoints = _as_positive_int(gen_opts["min_num_viewpoints"], "min_num_viewpoints")
        if min_num_viewpoints % 2 != 1:
            min_num_viewpoints += 1
        return (
            _as_positive_int(gen_opts["num_viewspheres"], "num_viewspheres")
            * min_num_viewpoints
            * _as_positive_int(gen_opts["num_inplane_rotations"], "num_inplane_rotations")
            * _as_positive_int(gen_opts["images_per_view"], "images_per_view")
        )

    def _cache_object_dirs(self, root: Path) -> tuple[Path, Path]:
        return (
            root / "templates" / "v1" / PIPELINE_DATASET_NAME / str(PIPELINE_OBJECT_ID),
            root / "object_repre" / "v1" / PIPELINE_DATASET_NAME / str(PIPELINE_OBJECT_ID),
        )

    def _cache_is_complete(self, root: Path, *, expected_template_count: int) -> bool:
        templates_dir, repre_dir = self._cache_object_dirs(root)
        repre_path = repre_dir / "repre.pth"
        if not templates_dir.is_dir() or not repre_path.is_file() or repre_path.stat().st_size <= 0:
            return False
        for subdir in ("rgb", "depth", "mask"):
            template_dir = templates_dir / subdir
            if not template_dir.is_dir():
                return False
            for template_id in range(expected_template_count):
                template_path = template_dir / f"template_{template_id:04d}.png"
                if not template_path.is_file() or template_path.stat().st_size <= 0:
                    return False
        return True

    def _clean_cache_if_incomplete(self, *, cache_dir: Path, expected_template_count: int) -> None:
        if cache_dir.exists() and not self._cache_is_complete(
            cache_dir,
            expected_template_count=expected_template_count,
        ):
            logger.warning("Removing incomplete GoTrack template cache %s", cache_dir)
            _remove_path(cache_dir)

    def _clean_project_cache_targets(self, *, project_dir: Path) -> None:
        project_templates, project_repre = self._cache_object_dirs(project_dir / "bop_datasets")
        for path in (project_templates, project_repre):
            if path.exists() or path.is_symlink():
                _remove_path(path)

    def _install_template_cache(self, *, project_dir: Path, cache_dir: Path, expected_template_count: int) -> bool:
        if not self._cache_is_complete(cache_dir, expected_template_count=expected_template_count):
            return False
        cache_templates, cache_repre = self._cache_object_dirs(cache_dir)
        project_templates, project_repre = self._cache_object_dirs(project_dir / "bop_datasets")
        self._clean_project_cache_targets(project_dir=project_dir)
        _safe_link_or_copy_dir(cache_templates, project_templates)
        _safe_link_or_copy_dir(cache_repre, project_repre)
        return True

    def _store_template_cache(
        self,
        *,
        project_dir: Path,
        cache_dir: Path,
        payload: dict[str, Any],
        expected_template_count: int,
    ) -> bool:
        if self._cache_is_complete(cache_dir, expected_template_count=expected_template_count):
            return False
        project_templates, project_repre = self._cache_object_dirs(project_dir / "bop_datasets")
        if not self._cache_is_complete(project_dir / "bop_datasets", expected_template_count=expected_template_count):
            return False

        tmp_dir = cache_dir.with_name(f"{cache_dir.name}.tmp-{uuid4().hex[:8]}")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        try:
            tmp_templates, tmp_repre = self._cache_object_dirs(tmp_dir)
            _copy_dir_contents(project_templates, tmp_templates)
            _copy_dir_contents(project_repre, tmp_repre)
            _write_json(
                tmp_dir / "cache_meta.json",
                {
                    "schema": 2,
                    "payload": payload,
                    "expected_template_count": expected_template_count,
                    "template_subdirs": ["rgb", "depth", "mask"],
                },
            )
            if not self._cache_is_complete(tmp_dir, expected_template_count=expected_template_count):
                shutil.rmtree(tmp_dir)
                return False
            cache_dir.parent.mkdir(parents=True, exist_ok=True)
            if cache_dir.exists():
                if self._cache_is_complete(cache_dir, expected_template_count=expected_template_count):
                    shutil.rmtree(tmp_dir)
                    return False
                _remove_path(cache_dir)
            tmp_dir.rename(cache_dir)
            return True
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def _seed_template_cache_from_runs(
        self,
        *,
        out_root: Path,
        current_project_dir: Path,
        cache_dir: Path,
        payload: dict[str, Any],
        expected_template_count: int,
    ) -> bool:
        if self._cache_is_complete(cache_dir, expected_template_count=expected_template_count):
            return True
        if payload.get("onboarding_overrides"):
            return False
        model_sha = payload["model_sha256"]
        for candidate in out_root.iterdir() if out_root.is_dir() else ():
            if candidate == current_project_dir or candidate.name == "template_cache" or not candidate.is_dir():
                continue
            candidate_model = candidate / "bop_datasets" / PIPELINE_DATASET_NAME / "models" / f"obj_{PIPELINE_OBJECT_ID:06d}.ply"
            if not candidate_model.is_file():
                continue
            try:
                if _sha256_file(candidate_model) != model_sha:
                    continue
            except OSError:
                continue
            if self._store_template_cache(
                project_dir=candidate,
                cache_dir=cache_dir,
                payload=payload,
                expected_template_count=expected_template_count,
            ):
                return True
            if self._cache_is_complete(cache_dir, expected_template_count=expected_template_count):
                return True
        return False

    def run(
        self,
        *,
        object_id: str,
        image_path: str | Path,
        mesh_path: str | Path,
        camera_intrinsics: dict[str, Any],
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
        repo, checkpoint, fastsam, python, out_root = self._runtime_paths()
        onboarding_preset_value = normalize_onboarding_preset(onboarding_preset)
        onboarding_overrides = _preset_overrides(onboarding_preset_value)
        debug_enabled = self.debug if debug_visualizations is None else bool(debug_visualizations)
        out_root.mkdir(parents=True, exist_ok=True)
        run_name = f"{_safe_run_component(run_id or object_id)}-{uuid4().hex[:10]}"
        project_dir = out_root / run_name
        project_meta = prepare_bop_project(
            project_dir=project_dir,
            image_path=image_path,
            mesh_path=mesh_path,
            camera_intrinsics=camera_intrinsics,
            object_id=object_id,
            mesh_scale_to_mm=mesh_scale_to_mm,
        )
        cache_enabled = self.template_cache_enabled if use_template_cache is None else bool(use_template_cache)
        cache_payload: dict[str, Any] | None = None
        template_cache_key: str | None = None
        template_cache_dir: Path | None = None
        expected_template_count = self._expected_template_count(onboarding_preset_value)
        template_cache_hit = False
        template_cache_seeded = False
        template_cache_stored = False
        if cache_enabled:
            cache_payload = self._template_cache_payload(
                repo=repo,
                prepared_model_path=Path(project_meta["model_path"]),
                onboarding_preset=onboarding_preset_value,
            )
            template_cache_key = _cache_key(cache_payload)
            template_cache_dir = self._template_cache_root(out_root) / template_cache_key
            self._clean_cache_if_incomplete(
                cache_dir=template_cache_dir,
                expected_template_count=expected_template_count,
            )
            template_cache_seeded = self._seed_template_cache_from_runs(
                out_root=out_root,
                current_project_dir=project_dir,
                cache_dir=template_cache_dir,
                payload=cache_payload,
                expected_template_count=expected_template_count,
            )
            template_cache_hit = self._install_template_cache(
                project_dir=project_dir,
                cache_dir=template_cache_dir,
                expected_template_count=expected_template_count,
            )
            if template_cache_hit:
                logger.info("Using GoTrack template cache %s", template_cache_dir)
            else:
                logger.info("GoTrack template cache miss for key %s", template_cache_key)
                self._clean_project_cache_targets(project_dir=project_dir)

        cmd = [
            python,
            "-m",
            "scripts.inference_pose_estimation",
            f"machine.root_dir={project_dir}",
            f"dataset_name={PIPELINE_DATASET_NAME}",
            "mode=localization",
            f"machine.num_workers={int(self.num_workers)}",
            f"model.gotrack.checkpoint_path={checkpoint}",
            f"model.num_iterations_refinement={int(num_iterations_refinement if num_iterations_refinement is not None else self.num_iterations_refinement)}",
            f"debug={str(bool(debug_enabled)).lower()}",
            f"model.onboarding.gen_templates_opts.object_lids=[{PIPELINE_OBJECT_ID}]",
            f"model.onboarding.gen_repre_opts.object_lids=[{PIPELINE_OBJECT_ID}]",
        ]
        for key, value in onboarding_overrides.get("gen_templates_opts", {}).items():
            cmd.append(f"model.onboarding.gen_templates_opts.{key}={value}")
        for key, value in onboarding_overrides.get("gen_repre_opts", {}).items():
            cmd.append(f"model.onboarding.gen_repre_opts.{key}={value}")
        if crop_rel_pad is not None:
            crop_rel_pad_value = _as_finite_float(crop_rel_pad, "crop_rel_pad", positive=True)
            cmd.extend(
                [
                    f"model.crop_rel_pad={crop_rel_pad_value}",
                    f"model.cnos.opts.crop_rel_pad={crop_rel_pad_value}",
                    f"model.foundpose.opts.crop_rel_pad={crop_rel_pad_value}",
                    f"++model.gotrack.opts.crop_rel_pad={crop_rel_pad_value}",
                ]
            )
        if cnos_min_box_size is not None:
            cnos_min_box_size_value = _as_finite_float(
                cnos_min_box_size, "cnos_min_box_size", positive=True
            )
            cmd.append(f"model.cnos.opts.min_box_size={cnos_min_box_size_value}")
        cnos_config = repo / "configs" / "model" / "cnos.yaml"
        cnos_config_text = cnos_config.read_text(encoding="utf-8", errors="ignore") if cnos_config.is_file() else ""
        if cnos_config_text and "FastSAM" in cnos_config_text:
            cmd.insert(9, f"model.cnos.segmentation_model.opts.model_path={fastsam}")
        if text_prompt and cnos_config_text and "text_prompt" in cnos_config_text:
            cmd.append(f"model.cnos.segmentation_model.opts.text_prompt={_hydra_string(text_prompt)}")

        env = os.environ.copy()
        python_paths = [
            str(repo),
            str(repo / "external" / "bop_toolkit"),
            str(repo / "external" / "dinov2"),
        ]
        if env.get("PYTHONPATH"):
            python_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(python_paths)
        env["PYOPENGL_PLATFORM"] = env.get("PYOPENGL_PLATFORM", "egl")
        env["TORCH_HOME"] = self.torch_home or str(out_root / "torch")
        Path(env["TORCH_HOME"]).expanduser().mkdir(parents=True, exist_ok=True)

        logger.info("Launching GoTrack pose pipeline in %s", project_dir)
        result = subprocess.run(
            cmd,
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=int(self.timeout_sec),
        )
        (project_dir / "gotrack_stdout.log").write_text(result.stdout or "", encoding="utf-8")
        (project_dir / "gotrack_stderr.log").write_text(result.stderr or "", encoding="utf-8")
        if result.returncode != 0:
            tail = ((result.stderr or "") + "\n" + (result.stdout or ""))[-4000:]
            raise RuntimeError(f"GoTrack pose pipeline exited with code {result.returncode}.\n{tail}")

        if cache_enabled and template_cache_dir is not None and cache_payload is not None:
            template_cache_stored = self._store_template_cache(
                project_dir=project_dir,
                cache_dir=template_cache_dir,
                payload=cache_payload,
                expected_template_count=expected_template_count,
            )

        result_dir = project_dir / "results" / "inference_pose_pipeline" / "localization" / PIPELINE_DATASET_NAME
        refined_csv = result_dir / f"{PIPELINE_RESULT_PREFIX}-refined_poses.csv"
        coarse_csv = result_dir / f"{PIPELINE_RESULT_PREFIX}-coarse_poses.csv"
        if not refined_csv.is_file():
            raise RuntimeError(f"GoTrack did not produce refined pose CSV: {refined_csv}")

        refined_pose = parse_bop_pose_csv(refined_csv)
        if refined_pose is None:
            raise RuntimeError(f"GoTrack refined pose CSV has no pose row for object {PIPELINE_OBJECT_ID}: {refined_csv}")
        coarse_pose = parse_bop_pose_csv(coarse_csv) if coarse_csv.is_file() else None
        selected_pose, selected_pose_source = select_pose(
            coarse_pose=coarse_pose,
            refined_pose=refined_pose,
            skip_refinement=bool(skip_refinement),
        )

        candidate_paths = {
            "refined_csv": refined_csv,
            "coarse_csv": coarse_csv,
            "detections_json": result_dir / f"{PIPELINE_RESULT_PREFIX}-2d_detections.json",
            "vis_all_png": result_dir / "vis_000000_all.png",
            "vis_foundpose_png": result_dir / "vis_000000_foundPose.png",
            "vis_gotrack_png": result_dir / "vis_000000_goTrack.png",
            "processed_detections_png": result_dir / "processed_detections_000000.png",
            "stdout_log": project_dir / "gotrack_stdout.log",
            "stderr_log": project_dir / "gotrack_stderr.log",
        }
        result_paths = {
            name: str(path)
            for name, path in candidate_paths.items()
            if path.is_file()
        }

        return {
            "object_id": object_id,
            "dataset_name": PIPELINE_DATASET_NAME,
            "scene_id": PIPELINE_SCENE_ID,
            "im_id": PIPELINE_IMAGE_ID,
            "internal_object_id": PIPELINE_OBJECT_ID,
            "refined_pose": refined_pose,
            "coarse_pose": coarse_pose,
            "selected_pose": selected_pose,
            "selected_pose_source": selected_pose_source,
            "run_dir": str(project_dir),
            "result_dir": str(result_dir),
            "result_paths": result_paths,
            "metadata": {
                "backend": "scripts.inference_pose_estimation",
                "repo_dir": str(repo),
                "checkpoint_path": str(checkpoint),
                "fastsam_checkpoint_path": str(fastsam),
                "python_bin": python,
                "torch_home": env["TORCH_HOME"],
                "debug_visualizations": bool(debug_enabled),
                "text_prompt": text_prompt,
                "onboarding_preset": onboarding_preset_value,
                "onboarding_overrides": onboarding_overrides,
                "crop_rel_pad": crop_rel_pad,
                "cnos_min_box_size": cnos_min_box_size,
                "num_iterations_refinement": int(num_iterations_refinement if num_iterations_refinement is not None else self.num_iterations_refinement),
                "skip_refinement": bool(skip_refinement),
                "template_cache_enabled": bool(cache_enabled),
                "template_cache_key": template_cache_key,
                "template_cache_dir": str(template_cache_dir) if template_cache_dir else None,
                "template_cache_hit": bool(template_cache_hit),
                "template_cache_seeded": bool(template_cache_seeded),
                "template_cache_stored": bool(template_cache_stored),
                "template_cache_expected_template_count": expected_template_count,
                "mesh_scale_to_mm": project_meta["mesh_scale_to_mm"],
                "camera_intrinsics": project_meta["camera_intrinsics"],
                "return_code": result.returncode,
                "stdout_tail": (result.stdout or "")[-1000:],
                "stderr_tail": (result.stderr or "")[-1000:],
            },
        }
