from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def discover_image_paths(capture_dir: str | Path) -> list[Path]:
    root = Path(capture_dir).resolve()
    if not root.exists():
        raise ValueError(f"Capture directory does not exist: {root}")
    image_paths = sorted(
        path for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise ValueError(f"No RGB images found in capture directory: {root}")
    return image_paths


def load_masks_from_dir(
    masks_dir: str | Path,
    image_paths: list[Path],
) -> dict[str, list[np.ndarray]]:
    root = Path(masks_dir).resolve()
    if not root.exists():
        raise ValueError(f"Masks directory does not exist: {root}")

    masks: dict[str, list[np.ndarray]] = {}
    stems = [path.stem for path in image_paths]

    for object_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        mask_list: list[np.ndarray] = []
        for stem in stems:
            matched = None
            for suffix in (".png", ".jpg", ".jpeg"):
                candidate = object_dir / f"{stem}{suffix}"
                if candidate.exists():
                    matched = candidate
                    break
            if matched is None:
                raise ValueError(
                    f"Missing mask for object '{object_dir.name}' and image '{stem}' in {object_dir}"
                )
            mask = np.asarray(Image.open(matched).convert("L")) > 0
            mask_list.append(mask)
        masks[object_dir.name] = mask_list

    if not masks:
        raise ValueError(f"No object mask folders found in: {root}")
    return masks


def to_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def tensor_rgb_to_uint8(image_tensor) -> np.ndarray:
    images = to_numpy(image_tensor)
    if images.ndim != 4:
        raise ValueError(f"Expected image tensor with shape [S, 3, H, W], got {images.shape}")
    images = np.clip(images.transpose(0, 2, 3, 1), 0.0, 1.0)
    return (images * 255.0).astype(np.uint8)


def write_ascii_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\n")
        handle.write("property float y\n")
        handle.write("property float z\n")
        handle.write("property uchar red\n")
        handle.write("property uchar green\n")
        handle.write("property uchar blue\n")
        handle.write("end_header\n")
        for point, color in zip(points, colors, strict=False):
            handle.write(
                f"{point[0]} {point[1]} {point[2]} {int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def export_scene_point_cloud(
    output_dir: Path,
    point_map,
    point_conf,
    image_tensor,
    min_confidence: float = 1.0,
    max_points: int = 200000,
) -> dict[str, str]:
    reconstruction_dir = output_dir / "reconstruction"
    reconstruction_dir.mkdir(parents=True, exist_ok=True)

    points = to_numpy(point_map).reshape(-1, 3)
    conf = to_numpy(point_conf).reshape(-1)
    colors = tensor_rgb_to_uint8(image_tensor).reshape(-1, 3)

    valid = np.isfinite(points).all(axis=1) & (conf >= min_confidence)
    points = points[valid]
    colors = colors[valid]

    if len(points) > max_points:
        step = max(1, len(points) // max_points)
        points = points[::step]
        colors = colors[::step]

    npy_path = reconstruction_dir / "scene_points.npy"
    ply_path = reconstruction_dir / "scene_points.ply"
    np.save(npy_path, points.astype(np.float32))
    write_ascii_ply(ply_path, points, colors)

    return {
        "scene_points_npy": str(npy_path.resolve()),
        "scene_points_ply": str(ply_path.resolve()),
    }


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


class VGGTReconstructor:
    def __init__(
        self,
        model_name: str = "facebook/VGGT-1B",
        device: str = "auto",
    ):
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        self.model_name = model_name

        if device == "auto":
            if torch.cuda.is_available():
                self.device = f"cuda:{torch.cuda.current_device()}"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.VGGT = VGGT
        self.load_and_preprocess_images = load_and_preprocess_images
        self.pose_encoding_to_extri_intri = pose_encoding_to_extri_intri

        self.model = self.VGGT.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def info(self) -> dict[str, Any]:
        return {
            "backend": "vggt",
            "model_name": self.model_name,
            "device": self.device,
        }

    def reconstruct_scene(
        self,
        image_paths: list[Path],
        output_dir: Path,
    ) -> dict[str, Any]:
        images_tensor = self.load_and_preprocess_images([str(path) for path in image_paths]).to(self.device)

        with torch.no_grad():
            predictions = self.model(images_tensor)
            extrinsic, intrinsic = self.pose_encoding_to_extri_intri(
                predictions["pose_enc"],
                images_tensor.shape[-2:],
            )
            extrinsic = extrinsic.squeeze(0)
            intrinsic = intrinsic.squeeze(0)
            depth_conf = predictions["depth_conf"].squeeze(0)
            point_map = predictions["world_points"].squeeze(0)
            point_conf = predictions["world_points_conf"].squeeze(0)
            image_tensor = predictions["images"].squeeze(0)

        point_cloud_paths = export_scene_point_cloud(
            output_dir=output_dir,
            point_map=point_map,
            point_conf=point_conf,
            image_tensor=image_tensor,
        )

        return {
            "scene_id": output_dir.name,
            "backend": "vggt",
            "model_name": self.model_name,
            "device": str(self.device),
            "num_images": len(image_paths),
            "capture_dir": str(image_paths[0].parent.resolve()) if image_paths else None,
            "output_dir": str(output_dir.resolve()),
            "artifacts": point_cloud_paths,
            "frames": [
                {
                    "frame_index": idx,
                    "image_path": str(image_paths[idx].resolve()),
                    "intrinsic": intrinsic[idx].detach().cpu().tolist(),
                    "extrinsic": extrinsic[idx].detach().cpu().tolist(),
                    "depth_confidence_mean": float(depth_conf[idx].detach().cpu().mean().item()),
                    "point_confidence_mean": float(point_conf[idx].detach().cpu().mean().item()),
                }
                for idx in range(len(image_paths))
            ],
        }

    def reconstruct_objects(
        self,
        image_paths: list[Path],
        masks: dict[str, list[np.ndarray]],
        output_dir: Path,
    ) -> dict[str, Any]:
        scene_result = self.reconstruct_scene(image_paths, output_dir)

        images_tensor = self.load_and_preprocess_images([str(path) for path in image_paths]).to(self.device)
        with torch.no_grad():
            predictions = self.model(images_tensor)
            point_map = predictions["world_points"].squeeze(0)

        objects_dir = output_dir / "reconstruction" / "objects"
        objects_dir.mkdir(parents=True, exist_ok=True)
        objects_result = []

        for object_id, mask_list in masks.items():
            if len(mask_list) != len(image_paths):
                raise ValueError(
                    f"Number of masks ({len(mask_list)}) for object '{object_id}' "
                    f"does not match number of images ({len(image_paths)})"
                )

            object_points: list[list[float]] = []
            mask_manifest = []
            for frame_idx, mask_array in enumerate(mask_list):
                mask = np.asarray(mask_array, dtype=bool)
                points = point_map[frame_idx].detach().cpu().numpy()
                if mask.shape != points.shape[:2]:
                    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
                    mask_img = mask_img.resize((points.shape[1], points.shape[0]), Image.Resampling.NEAREST)
                    mask = np.asarray(mask_img) > 127
                masked_points = points[mask]
                if masked_points.size:
                    object_points.extend(masked_points.reshape(-1, 3).tolist())
                mask_manifest.append(
                    {
                        "frame_index": frame_idx,
                        "selected_point_count": int(masked_points.shape[0]) if masked_points.ndim > 1 else 0,
                    }
                )

            object_dir = objects_dir / object_id
            object_dir.mkdir(parents=True, exist_ok=True)
            if object_points:
                points_array = np.asarray(object_points, dtype=np.float32)
                points_path = object_dir / "points.npy"
                np.save(points_path, points_array)
                ply_path = object_dir / "points.ply"
                colors = np.ones((len(points_array), 3), dtype=np.uint8) * 255
                write_ascii_ply(ply_path, points_array, colors)
                objects_result.append(
                    {
                        "object_id": object_id,
                        "point_count": len(object_points),
                        "artifacts": {
                            "points_npy": str(points_path.resolve()),
                            "points_ply": str(ply_path.resolve()),
                        },
                        "masks": mask_manifest,
                    }
                )

        return {
            "scene": scene_result,
            "objects": objects_result,
        }
