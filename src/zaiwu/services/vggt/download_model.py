"""
Download VGGT model weights from ModelScope.

Usage::

    zaiwu-vggt-download
    zaiwu-vggt-download --model-name facebook/VGGT-1B
    zaiwu-vggt-download --workspace-dir /data/models/vggt
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from zaiwu.platform.model_paths import service_models_dir

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "facebook/VGGT-1B"


def download(model_id: str, workspace: Path) -> Path:
    """Download VGGT model snapshot from ModelScope."""
    try:
        from modelscope import snapshot_download
    except ImportError:
        sys.exit("modelscope is required. Run: pip install modelscope")

    # Use last part of model_id as subdir name (e.g. "VGGT-1B")
    subdir = model_id.split("/")[-1] if "/" in model_id else model_id
    out_dir = workspace / subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Downloading {model_id} → {out_dir} …")
    local_path = snapshot_download(model_id=model_id, local_dir=str(out_dir))
    print(f"  ✓  Downloaded to: {local_path}")
    return Path(local_path)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Pre-download VGGT model weights from ModelScope.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Default model: facebook/VGGT-1B (~4GB)\n"
            "\n"
            "The VGGT package itself is installed via pip:\n"
            "  pip install 'zaiwu[vggt]'\n"
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional Zaiwu config file; used to resolve [models.global].root.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL,
        metavar="MS_MODEL_ID",
        help=f"ModelScope model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--workspace-dir",
        type=str,
        default=None,
        help="Root directory for model storage (default: <models.root>/vggt).",
    )
    args = parser.parse_args()

    workspace = (
        Path(args.workspace_dir).expanduser().resolve()
        if args.workspace_dir
        else service_models_dir("vggt", config_path=args.config)
    )
    workspace.mkdir(parents=True, exist_ok=True)

    print(f"Downloading VGGT model from ModelScope: {args.model_name}\n")
    model_dir = download(args.model_name, workspace)

    print()
    print("Done.")
    print(f"Workspace: {workspace}")
    print("\nSuggested TOML config (~/.zaiwu/config.toml):")
    print("  [services.vggt]")
    print(f'  vggt_model = "{model_dir}"')


if __name__ == "__main__":
    main()
