"""
Download Mesh4D model weights.

Hunyuan3D-2.1 weights are fetched from HuggingFace (via mirror if HF_ENDPOINT is set).
Deformation VAE / denoiser checkpoints must be downloaded manually from Google Drive
(the server cannot reach Google Drive) and placed under <ckpt-dir>/.

Usage:
    mesh4d-download --model-dir /autodl-fs/data/models/hunyuan3d-2.1
    zaiwu-mesh4d-download --model-dir /autodl-fs/data/models/hunyuan3d-2.1
"""
from __future__ import annotations

import argparse
import logging
import os

from zaiwu.platform.model_paths import default_service_asset_path

logger = logging.getLogger(__name__)

_HF_REPO = "tencent/Hunyuan3D-2.1"
_GDRIVE_IDS = {
    "deformation_vae.ckpt": "1e9YGQAuFr5BDN2--srDEMnoULb4ZP5sx",
    "denoiser.ckpt":        "1jeNwiP9-B1uyKvk3_yBN7Y9-D7YQxBc5",
}


def download_hunyuan(model_dir: str) -> None:
    """Download Hunyuan3D-2.1 from HuggingFace (or mirror)."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise RuntimeError("huggingface_hub is not installed. Run: pip install huggingface-hub")

    hf_endpoint = os.environ.get("HF_ENDPOINT", "")
    if hf_endpoint:
        logger.info("Using HF mirror: %s", hf_endpoint)

    logger.info("Downloading %s → %s", _HF_REPO, model_dir)
    snapshot_download(_HF_REPO, local_dir=model_dir)
    logger.info("Hunyuan3D-2.1 download complete.")


def print_gdrive_instructions(ckpt_dir: str) -> None:
    """Print manual download instructions for Google Drive checkpoints."""
    print(
        "\n"
        "=== Manual download required (Google Drive) ===\n"
        "The following checkpoints must be downloaded manually\n"
        "(the server cannot reach Google Drive):\n"
        "\n"
    )
    for fname, gdrive_id in _GDRIVE_IDS.items():
        dest = os.path.join(ckpt_dir, fname)
        print(f"  File : {fname}")
        print(f"  ID   : {gdrive_id}")
        print(f"  Dest : {dest}")
        print(f"  CMD  : gdown {gdrive_id} -O {dest}\n")
    print(
        "If you have gdown installed locally:\n"
        "  pip install gdown\n"
        "  gdown <ID> -O <dest>\n"
        "Then scp the files to the server:\n"
        "  scp <local_ckpt>/*.ckpt qingyan-mcps:<ckpt_dir>/\n"
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Download Mesh4D model weights.")
    parser.add_argument(
        "--config",
        default=None,
        help="Optional Zaiwu config file; used to resolve [models.global].root.",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Destination directory for Hunyuan3D-2.1 weights (default: <models.root>/mesh4d/hunyuan3d-2.1).",
    )
    parser.add_argument(
        "--ckpt-dir",
        default=None,
        help="Destination directory for ckpt/ weights (default: <models.root>/mesh4d/ckpt).",
    )
    parser.add_argument(
        "--skip-hf", action="store_true",
        help="Skip the HuggingFace download (e.g. if already downloaded).",
    )
    args = parser.parse_args()

    model_dir = args.model_dir or str(
        default_service_asset_path("mesh4d", "model_dir", config_path=args.config)
    )
    ckpt_dir = args.ckpt_dir or str(
        default_service_asset_path("mesh4d", "ckpt_dir", config_path=args.config)
    )

    if not args.skip_hf:
        download_hunyuan(model_dir)

    print_gdrive_instructions(ckpt_dir)


if __name__ == "__main__":
    main()
