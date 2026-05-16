from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from zaiwu.platform.model_paths import service_models_dir

logger = logging.getLogger(__name__)
DEFAULT_REPO = "https://github.com/facebookresearch/gotrack.git"
DEFAULT_CHECKPOINT_URL = "https://media.githubusercontent.com/media/facebookresearch/gotrack/main/gotrack_checkpoint.pt"


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_repo(repo_dir: Path, repo_url: str) -> None:
    if repo_dir.exists():
        _run(["git", "-C", str(repo_dir), "pull", "--ff-only"])
        _run(["git", "-C", str(repo_dir), "submodule", "update", "--init", "--recursive"])
        return
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    _run(["git", "clone", "--recurse-submodules", repo_url, str(repo_dir)])


def ensure_checkpoint(checkpoint_path: Path, checkpoint_url: str) -> None:
    if checkpoint_path.exists() and checkpoint_path.stat().st_size > 1024 * 1024:
        logger.info("Checkpoint already exists: %s", checkpoint_path)
        return
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    _run(["curl", "-L", checkpoint_url, "-o", str(checkpoint_path)])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Clone GoTrack and download the official checkpoint.")
    parser.add_argument("--config", type=str, default=None, help="Optional Zaiwu config file; used to resolve [models.global].root.")
    parser.add_argument("--workspace-dir", type=str, default=None, help="Workspace root (default: <models.root>/gotrack).")
    parser.add_argument("--repo-url", type=str, default=DEFAULT_REPO, help=f"Official GoTrack repository URL (default: {DEFAULT_REPO}).")
    parser.add_argument("--checkpoint-url", type=str, default=DEFAULT_CHECKPOINT_URL, help="Direct URL to the official GoTrack checkpoint.")
    args = parser.parse_args()

    workspace = (
        Path(args.workspace_dir).expanduser().resolve()
        if args.workspace_dir
        else service_models_dir("gotrack", config_path=args.config)
    )
    repo_dir = workspace / "gotrack"
    checkpoint_path = repo_dir / "gotrack_checkpoint.pt"

    try:
        ensure_repo(repo_dir, args.repo_url)
        ensure_checkpoint(checkpoint_path, args.checkpoint_url)
    except subprocess.CalledProcessError as exc:
        sys.exit(f"GoTrack download failed: {exc}")

    print("Done.")
    print(f"Repo: {repo_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print()
    print("Suggested TOML config (~/.zaiwu/config.toml):")
    print("  [services.gotrack]")
    print("  enabled = true")
    print(f'  repo_dir = "{repo_dir}"')
    print(f'  checkpoint_path = "{checkpoint_path}"')
    print('  device = "cuda"')
    print("  port = 19013")


if __name__ == "__main__":
    main()
