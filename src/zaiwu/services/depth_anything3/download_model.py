#!/usr/bin/env python3
"""
Download Depth Anything 3 model weights from HuggingFace Hub.

Usage:
    zaiwu-depth-anything3-download                        # downloads DA3MONO-LARGE (default)
    zaiwu-depth-anything3-download --model mono           # same
    zaiwu-depth-anything3-download --model metric         # DA3METRIC-LARGE
    zaiwu-depth-anything3-download --model large          # DA3-LARGE-1.1
    zaiwu-depth-anything3-download --model nested         # DA3NESTED-GIANT-LARGE-1.1 (best quality)
    zaiwu-depth-anything3-download --all                  # all variants
    zaiwu-depth-anything3-download --workspace-dir /data/models/depth-anything
    HF_ENDPOINT=https://hf-mirror.com zaiwu-depth-anything3-download
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from zaiwu.platform.model_paths import service_models_dir

logger = logging.getLogger(__name__)

# Short alias → HuggingFace repo ID
MODELS: dict[str, str] = {
    "mono":   "depth-anything/DA3MONO-LARGE",         # 0.35B  relative monocular depth (default)
    "metric": "depth-anything/DA3METRIC-LARGE",       # 0.35B  metric depth
    "large":  "depth-anything/DA3-LARGE-1.1",         # 0.35B  multi-view relative depth
    "nested": "depth-anything/DA3NESTED-GIANT-LARGE-1.1",  # 1.40B  best quality, needs ~24 GB VRAM
}

MODEL_DESCRIPTIONS: dict[str, str] = {
    "mono":   "Monocular relative depth — best choice for StreamSplat pipeline",
    "metric": "Metric (absolute) depth — use when real-world scale matters",
    "large":  "Multi-view relative depth — good for multi-camera scenes",
    "nested": "Nested giant+large model — highest quality, needs most VRAM",
}


def download(model_key: str, workspace: Path) -> Path:
    """Download Depth Anything 3 model snapshot to a local directory."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("huggingface_hub not installed. Run: pip install huggingface_hub")

    repo_id = MODELS.get(model_key, model_key)
    # Use last part of repo_id as subdir name (e.g. "DA3MONO-LARGE")
    subdir = repo_id.split("/")[-1] if "/" in repo_id else repo_id
    out_dir = workspace / subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Downloading {repo_id} → {out_dir} …")
    local_path = snapshot_download(repo_id=repo_id, local_dir=str(out_dir))
    print(f"  ✓  Downloaded to: {local_path}")
    return Path(local_path)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Pre-download Depth Anything 3 model weights from HuggingFace Hub.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            f"  {alias:<8}  {MODEL_DESCRIPTIONS[alias]}" for alias in MODELS
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional Zaiwu config file; used to resolve [models.global].root.",
    )
    parser.add_argument(
        "--model",
        default="mono",
        metavar="ALIAS_OR_HF_ID",
        help=(
            "Model alias (mono/metric/large/nested) or full HF repo ID "
            "(default: mono = DA3MONO-LARGE)."
        ),
    )
    parser.add_argument(
        "--workspace-dir",
        type=str,
        default=None,
        help="Root directory for model storage (default: <models.root>/depth_anything3).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all model variants (mono, metric, large, nested).",
    )
    args = parser.parse_args()

    workspace = (
        Path(args.workspace_dir).expanduser().resolve()
        if args.workspace_dir
        else service_models_dir("depth_anything3", config_path=args.config)
    )
    workspace.mkdir(parents=True, exist_ok=True)

    hf_endpoint = os.environ.get("HF_ENDPOINT")
    if hf_endpoint:
        logger.info("Using HuggingFace endpoint: %s", hf_endpoint)

    if args.all:
        targets = list(MODELS.keys())
    else:
        targets = [args.model]

    print(f"Downloading {len(targets)} model(s):\n")
    for key in targets:
        repo_id = MODELS.get(key, key)
        alias = next((k for k, v in MODELS.items() if v == repo_id), key)
        desc = MODEL_DESCRIPTIONS.get(alias, "")
        print(f"[{alias}] {repo_id}")
        if desc:
            print(f"        {desc}")
        download(key, workspace)
        print()

    print("Done.")
    print(f"Workspace: {workspace}")
    print("\nSuggested TOML config (~/.zaiwu/config.toml):")
    print("  [services.depth_anything3]")
    print(f'  model = "{workspace / "DA3MONO-LARGE"}"')


if __name__ == "__main__":
    main()
