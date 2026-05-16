#!/usr/bin/env python3
"""
Download StreamSplat model weights.

Two files are needed:
  1. streamsplat.safetensors   — main StreamSplat checkpoint (Google Drive)
  2. depth_anything_v2_vitl.pth — Depth Anything V2 encoder used inside
                                   the StreamSplat model (HuggingFace Hub)

Usage:
    # Download both (default)
    python download_model.py --output-dir /path/to/StreamSplat/checkpoints

    # Skip the depth model (if already downloaded)
    python download_model.py --output-dir ./checkpoints --skip-depth-model

    # Only download the StreamSplat checkpoint
    python download_model.py --output-dir ./checkpoints --checkpoint-only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from zaiwu.platform.model_paths import service_models_dir

# ──────────────────────────────────────────────────────────────────────────────
# Source locations
# ──────────────────────────────────────────────────────────────────────────────

# Google Drive folder that contains streamsplat.safetensors
# https://drive.google.com/drive/folders/1miH90t-hTwxfv0lc876_x1Xc7ZkoOFCY
STREAMSPLAT_GDRIVE_FOLDER_ID = "1miH90t-hTwxfv0lc876_x1Xc7ZkoOFCY"
STREAMSPLAT_FILENAME = "streamsplat.safetensors"

# Depth Anything V2 Large — used as the depth encoder inside StreamSplat
DA_V2_HF_REPO = "depth-anything/Depth-Anything-V2-Large"
DA_V2_FILENAME = "depth_anything_v2_vitl.pth"

# ──────────────────────────────────────────────────────────────────────────────
# Download helpers
# ──────────────────────────────────────────────────────────────────────────────

def _require(package: str, install: str) -> None:
    """Exit with a helpful message if a package is missing."""
    try:
        __import__(package)
    except ImportError:
        sys.exit(f"{package} not installed. Run: pip install {install}")


def download_streamsplat(output_dir: Path) -> Path:
    """Download streamsplat.safetensors from Google Drive."""
    _require("gdown", "gdown")
    import gdown

    dest = output_dir / STREAMSPLAT_FILENAME
    if dest.exists():
        print(f"  ✓  Already exists: {dest}  (skipping)")
        return dest

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading StreamSplat checkpoint from Google Drive …")
    print(f"  Folder ID : {STREAMSPLAT_GDRIVE_FOLDER_ID}")
    print(f"  Output    : {output_dir}/")

    # Download the entire folder; gdown will place files directly in output_dir
    gdown.download_folder(
        id=STREAMSPLAT_GDRIVE_FOLDER_ID,
        output=str(output_dir),
        quiet=False,
        use_cookies=False,
    )

    if dest.exists():
        print(f"  ✓  Saved: {dest}")
    else:
        # gdown sometimes creates a subdirectory; search one level deep
        candidates = list(output_dir.rglob(STREAMSPLAT_FILENAME))
        if candidates:
            src = candidates[0]
            src.rename(dest)
            print(f"  ✓  Moved {src.name} → {dest}")
        else:
            print(
                f"\n  ⚠  {STREAMSPLAT_FILENAME} not found after download.\n"
                f"     Check the folder manually:\n"
                f"     https://drive.google.com/drive/folders/{STREAMSPLAT_GDRIVE_FOLDER_ID}\n"
                f"     and place the file at: {dest}",
                file=sys.stderr,
            )

    return dest


def download_depth_anything_v2(output_dir: Path) -> Path:
    """Download depth_anything_v2_vitl.pth from HuggingFace Hub."""
    _require("huggingface_hub", "huggingface_hub")
    from huggingface_hub import hf_hub_download

    dest = output_dir / DA_V2_FILENAME
    if dest.exists():
        print(f"  ✓  Already exists: {dest}  (skipping)")
        return dest

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading Depth Anything V2 (vitl) from HuggingFace …")
    print(f"  Repo : {DA_V2_HF_REPO}")

    downloaded = hf_hub_download(
        repo_id=DA_V2_HF_REPO,
        filename=DA_V2_FILENAME,
        local_dir=str(output_dir),
    )
    print(f"  ✓  Saved: {downloaded}")
    return Path(downloaded)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download StreamSplat model weights.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Files downloaded:\n"
            f"  {STREAMSPLAT_FILENAME:<35}  Google Drive  (main StreamSplat checkpoint)\n"
            f"  {DA_V2_FILENAME:<35}  HuggingFace   (Depth Anything V2 encoder)\n"
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional Zaiwu config file; used to resolve [models.global].root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory to save checkpoints (default: <models.root>/streamsplat).",
    )
    parser.add_argument(
        "--skip-depth-model",
        action="store_true",
        help="Skip downloading depth_anything_v2_vitl.pth.",
    )
    parser.add_argument(
        "--checkpoint-only",
        action="store_true",
        help="Alias for --skip-depth-model.",
    )
    args = parser.parse_args()

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else service_models_dir("streamsplat", config_path=args.config)
    )
    skip_depth = args.skip_depth_model or args.checkpoint_only

    print(f"Output directory: {output_dir}\n")

    print(f"[1/{'1' if skip_depth else '2'}] StreamSplat checkpoint")
    download_streamsplat(output_dir)
    print()

    if not skip_depth:
        print("[2/2] Depth Anything V2 encoder")
        download_depth_anything_v2(output_dir)
        print()

    print("All downloads complete.")
    print()
    print("Start the MCP server with:")
    print(f"  zaiwu-streamsplat --checkpoint-path {output_dir / STREAMSPLAT_FILENAME}")


if __name__ == "__main__":
    main()
