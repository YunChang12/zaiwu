"""
Download Grounding DINO model weights from ModelScope.

Usage::

    zaiwu-grounding-dino-download
    zaiwu-grounding-dino-download --model-name base
    zaiwu-grounding-dino-download --workspace-dir /data/models/grounding-dino
    zaiwu-grounding-dino-download --all
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from zaiwu.platform.model_paths import service_models_dir

logger = logging.getLogger(__name__)

MODELS: dict[str, str] = {
    "tiny": "IDEA-Research/grounding-dino-tiny",
    "base": "IDEA-Research/grounding-dino-base",
}

DEFAULT_MODEL = "base"


def download(model_key: str, workspace: Path) -> Path:
    """Download Grounding DINO model snapshot from ModelScope."""
    try:
        from modelscope import snapshot_download
    except ImportError:
        sys.exit("modelscope is required. Run: pip install modelscope")

    model_id = MODELS.get(model_key, model_key)
    out_dir = workspace / model_key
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
        description="Pre-download Grounding DINO model weights from ModelScope.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Available aliases:\n"
            "  tiny   IDEA-Research/grounding-dino-tiny  (~700MB)\n"
            "  base   IDEA-Research/grounding-dino-base  (~900MB, default)\n"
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
        help="Model alias (tiny/base) or full ModelScope model ID (default: base).",
    )
    parser.add_argument(
        "--workspace-dir",
        type=str,
        default=None,
        help="Root directory for model storage (default: <models.root>/grounding_dino).",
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
        else service_models_dir("grounding_dino", config_path=args.config)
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
    print("  [services.grounding_dino]")
    print(f'  model_name = "{workspace / DEFAULT_MODEL}"')


if __name__ == "__main__":
    main()
