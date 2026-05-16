"""
Download SAM 2 model checkpoint from ModelScope.

Usage::

    zaiwu-sam2-download
    zaiwu-sam2-download --model-name small
    zaiwu-sam2-download --workspace-dir /data/models/sam2
    zaiwu-sam2-download --all
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from zaiwu.platform.model_paths import service_models_dir

logger = logging.getLogger(__name__)

MODELS: dict[str, dict[str, str]] = {
    "large": {
        "repo": "facebook/sam2.1-hiera-large",
        "checkpoint": "sam2.1_hiera_large.pt",
        "config": "sam2.1_hiera_l.yaml",
    },
    "base-plus": {
        "repo": "facebook/sam2.1-hiera-base-plus",
        "checkpoint": "sam2.1_hiera_base_plus.pt",
        "config": "sam2.1_hiera_b+.yaml",
    },
    "small": {
        "repo": "facebook/sam2.1-hiera-small",
        "checkpoint": "sam2.1_hiera_small.pt",
        "config": "sam2.1_hiera_s.yaml",
    },
    "tiny": {
        "repo": "facebook/sam2.1-hiera-tiny",
        "checkpoint": "sam2.1_hiera_tiny.pt",
        "config": "sam2.1_hiera_t.yaml",
    },
}

DEFAULT_MODEL = "large"


def download(model_key: str, workspace: Path) -> Path:
    """Download SAM 2 checkpoint from ModelScope."""
    try:
        from modelscope import snapshot_download
    except ImportError:
        sys.exit("modelscope is required. Run: pip install modelscope")

    info = MODELS.get(model_key)
    if info is None:
        # Treat as a raw repo ID — download everything
        out_dir = workspace / "custom"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Downloading {model_key} (full snapshot) → {out_dir} …")
        local = snapshot_download(model_id=model_key, local_dir=str(out_dir))
        print(f"  ✓  Downloaded to: {local}")
        return Path(local)

    repo = info["repo"]
    ckpt_name = info["checkpoint"]

    out_dir = workspace / model_key
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Downloading {repo} → {out_dir} …")
    local_dir = snapshot_download(model_id=repo, local_dir=str(out_dir))
    print(f"  ✓  Downloaded to: {local_dir}")

    ckpt_path = out_dir / ckpt_name
    if ckpt_path.exists():
        print(f"  ✓  Checkpoint: {ckpt_path}")
    else:
        logger.warning("Checkpoint %s not found in download; model may use safetensors format.", ckpt_name)

    return Path(local_dir)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Pre-download SAM 2 model checkpoint from ModelScope.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Available aliases:\n"
            "  large       facebook/sam2.1-hiera-large      (~900MB, default, best quality)\n"
            "  base-plus   facebook/sam2.1-hiera-base-plus  (~320MB)\n"
            "  small       facebook/sam2.1-hiera-small      (~185MB)\n"
            "  tiny        facebook/sam2.1-hiera-tiny       (~155MB)\n"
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
        metavar="ALIAS_OR_MS_ID",
        help="Model alias (large/base-plus/small/tiny) or full ModelScope model ID (default: large).",
    )
    parser.add_argument(
        "--workspace-dir",
        type=str,
        default=None,
        help="Root directory for model storage (default: <models.root>/sam2).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all model variants.",
    )
    args = parser.parse_args()

    workspace = (
        Path(args.workspace_dir).expanduser().resolve()
        if args.workspace_dir
        else service_models_dir("sam2", config_path=args.config)
    )
    workspace.mkdir(parents=True, exist_ok=True)

    if args.all:
        targets = list(MODELS.keys())
    else:
        targets = [args.model_name]

    print(f"Downloading {len(targets)} model(s) from ModelScope:\n")
    for key in targets:
        download(key, workspace)
        print()

    print("Done.")
    print(f"Workspace: {workspace}")
    print("\nSuggested TOML config (~/.zaiwu/config.toml):")
    ckpt = workspace / "large" / "sam2.1_hiera_large.pt"
    print("  [services.sam2]")
    print(f'  model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"')
    print(f'  checkpoint = "{ckpt}"')


if __name__ == "__main__":
    main()
