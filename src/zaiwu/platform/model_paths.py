"""Shared model-root conventions for Zaiwu services."""
from __future__ import annotations

from pathlib import Path

from zaiwu.platform.config import models_root_path

SERVICE_ASSET_LAYOUT: dict[str, dict[str, tuple[str, ...]]] = {
    "depth_anything3": {
        "workspace_dir": (),
        "model": ("DA3MONO-LARGE",),
    },
    "streamsplat": {
        "workspace_dir": (),
        "checkpoint_path": ("streamsplat.safetensors",),
    },
    "sam3": {
        "workspace_dir": (),
        "model_path": ("sam3.pt",),
    },
    "sam3d": {
        "workspace_dir": (),
    },
    "grounding_dino": {
        "workspace_dir": (),
        "model_name": ("base",),
    },
    "sam2": {
        "workspace_dir": (),
        "checkpoint": ("large", "sam2.1_hiera_large.pt"),
    },
    "vggt": {
        "workspace_dir": (),
        "vggt_model": ("VGGT-1B",),
    },
    "gotrack": {
        "workspace_dir": (),
        "repo_dir": ("gotrack",),
        "checkpoint_path": ("gotrack", "gotrack_checkpoint.pt"),
    },
    "mesh4d": {
        "workspace_dir": (),
        "model_dir": ("hunyuan3d-2.1",),
        "ckpt_dir": ("ckpt",),
        "hunyuan_model_path": ("hunyuan3d-2.1",),
        "ckpt_path": ("ckpt", "denoiser.ckpt"),
    },
    "hunyuan3d_shapevae": {
        "workspace_dir": (),
        "model": ("Hunyuan3D-2mini",),
    },
    "hunyuan3d_image2mesh": {
        "workspace_dir": (),
        "model": ("hunyuan3d-2.1",),
    },
}

REMOTE_MODEL_FALLBACKS: dict[str, dict[str, str]] = {
    "depth_anything3": {"model": "depth-anything/DA3MONO-LARGE"},
    "grounding_dino": {"model_name": "IDEA-Research/grounding-dino-base"},
    "vggt": {"vggt_model": "facebook/VGGT-1B"},
    "hunyuan3d_shapevae": {"model": "tencent/Hunyuan3D-2mini"},
    "hunyuan3d_image2mesh": {"model": "tencent/Hunyuan3D-2.1"},
}


def service_models_dir(
    service: str,
    *,
    config_path: str | None = None,
    environment: str | None = None,
) -> Path:
    """Return the per-service model directory under the shared models root."""
    return models_root_path(config_path, environment=environment) / service


def default_service_asset_path(
    service: str,
    asset_name: str,
    *,
    config_path: str | None = None,
    environment: str | None = None,
) -> Path | None:
    """Return the conventional asset path for a service setting, if defined."""
    parts = SERVICE_ASSET_LAYOUT.get(service, {}).get(asset_name)
    if parts is None:
        return None
    return service_models_dir(service, config_path=config_path, environment=environment).joinpath(*parts)


def resolve_path_setting(
    service: str,
    asset_name: str,
    current_value: str | None,
    *,
    config_path: str | None = None,
    environment: str | None = None,
) -> str | None:
    """Resolve a path-like setting from config or the conventional model-root location."""
    if current_value:
        return str(current_value)
    default_path = default_service_asset_path(service, asset_name, config_path=config_path, environment=environment)
    return str(default_path) if default_path is not None else None


def resolve_model_setting(
    service: str,
    asset_name: str,
    current_value: str | None,
    *,
    config_path: str | None = None,
    environment: str | None = None,
) -> str | None:
    """Resolve a model identifier, preferring a local conventional path when it exists."""
    if current_value:
        return str(current_value)
    default_path = default_service_asset_path(service, asset_name, config_path=config_path, environment=environment)
    if default_path is not None and default_path.exists():
        return str(default_path)
    fallback = REMOTE_MODEL_FALLBACKS.get(service, {}).get(asset_name)
    if fallback is not None:
        return fallback
    return str(default_path) if default_path is not None else None


def service_required_config_available(
    service: str,
    required_key: str | None,
    current_value: object,
    *,
    config_path: str | None = None,
    environment: str | None = None,
) -> bool:
    """Return True when a required setting is explicitly configured or inferable from the model root."""
    if required_key is None:
        return False
    if current_value not in (None, "", False):
        return True
    default_path = default_service_asset_path(service, required_key, config_path=config_path, environment=environment)
    return bool(default_path and default_path.exists())
