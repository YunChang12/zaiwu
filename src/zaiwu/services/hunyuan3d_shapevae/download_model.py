"""
Download Hunyuan3D-2mini ShapeVAE weights from HuggingFace.

Usage:
    zaiwu-hunyuan3d-shapevae-download
    zaiwu-hunyuan3d-shapevae-download --workspace-dir /data/models/hunyuan3d_shapevae
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from zaiwu.platform.model_paths import service_models_dir

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "tencent/Hunyuan3D-2mini"
DEFAULT_MODEL_SUBFOLDER = "hunyuan3d-vae-v2-mini-withencoder"


def download(model_id: str, workspace: Path, model_subfolder: str) -> Path:
    """Download the ShapeVAE snapshot into the Zaiwu model workspace."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required. Run: pip install huggingface-hub") from exc

    subdir = model_id.split("/")[-1] if "/" in model_id else model_id
    out_dir = workspace / subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading %s/%s -> %s", model_id, model_subfolder, out_dir)
    local_path = snapshot_download(
        repo_id=model_id,
        local_dir=str(out_dir),
        allow_patterns=[f"{model_subfolder}/*"],
    )
    return Path(local_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Download Hunyuan3D-2mini ShapeVAE weights.")
    parser.add_argument(
        "--config",
        default=None,
        help="Optional Zaiwu config file; used to resolve [models.global].root.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"HuggingFace model ID (default: {DEFAULT_MODEL}).")
    parser.add_argument(
        "--model-subfolder",
        default=DEFAULT_MODEL_SUBFOLDER,
        help=f"ShapeVAE subfolder to download (default: {DEFAULT_MODEL_SUBFOLDER}).",
    )
    parser.add_argument(
        "--workspace-dir",
        type=str,
        default=None,
        help="Root directory for model storage (default: <models.root>/hunyuan3d_shapevae).",
    )
    args = parser.parse_args()

    workspace = (
        Path(args.workspace_dir).expanduser().resolve()
        if args.workspace_dir
        else service_models_dir("hunyuan3d_shapevae", config_path=args.config)
    )
    workspace.mkdir(parents=True, exist_ok=True)

    model_dir = download(args.model, workspace, args.model_subfolder)
    print("Done.")
    print(f"Model snapshot: {model_dir}")
    print("\nSuggested TOML config (~/.zaiwu/config.toml):")
    print("  [services.hunyuan3d_shapevae]")
    print(f'  model = "{model_dir}"')
    print(f'  model_subfolder = "{args.model_subfolder}"')


if __name__ == "__main__":
    main()
