"""Artifact storage primitives shared across platform subsystems."""
from __future__ import annotations

import json
import logging
import mimetypes
import shutil
import threading
import time
from pathlib import Path
from uuid import uuid4

from zaiwu.platform.models import ArtifactRef

logger = logging.getLogger(__name__)

DEFAULT_STORAGE_DIR = "/tmp/zaiwu/files"
DEFAULT_MAX_UPLOAD_MB = 500
DEFAULT_FILE_TTL_HOURS = 24.0


class ArtifactStore:
    """Store artifacts under a single root with sidecar metadata."""

    def __init__(
        self,
        storage_dir: str = DEFAULT_STORAGE_DIR,
        max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB,
        file_ttl_hours: float = DEFAULT_FILE_TTL_HOURS,
    ) -> None:
        self.storage_dir = Path(storage_dir).expanduser().resolve()
        self.metadata_dir = self.storage_dir / ".metadata"
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.max_upload_bytes = max_upload_mb * 1024 * 1024
        self.file_ttl_hours = file_ttl_hours
        self._file_ttl_seconds = file_ttl_hours * 3600
        self._cleanup_lock = threading.Lock()
        self._start_cleanup_thread()

    def _start_cleanup_thread(self) -> None:
        def _run() -> None:
            while True:
                time.sleep(3600)
                self.cleanup_expired()

        thread = threading.Thread(target=_run, daemon=True, name="zaiwu-artifact-cleanup")
        thread.start()

    def _metadata_path(self, artifact_id: str) -> Path:
        safe_name = artifact_id.replace("/", "__")
        return self.metadata_dir / f"{safe_name}.json"

    def resolve(self, artifact_id: str) -> Path:
        path = (self.storage_dir / artifact_id).resolve()
        try:
            path.relative_to(self.storage_dir)
        except ValueError as exc:
            raise ValueError(f"artifact_id {artifact_id!r} escapes storage directory") from exc
        return path

    def _write_metadata(self, artifact: ArtifactRef) -> None:
        self._metadata_path(artifact.artifact_id).write_text(
            json.dumps(artifact.to_dict(), ensure_ascii=True, sort_keys=True, indent=2),
            encoding="utf-8",
        )

    def _infer_artifact(self, path: Path) -> ArtifactRef:
        artifact_id = str(path.relative_to(self.storage_dir))
        metadata_path = self._metadata_path(artifact_id)
        if metadata_path.exists():
            try:
                data = json.loads(metadata_path.read_text(encoding="utf-8"))
                return ArtifactRef(**data)
            except Exception:
                logger.warning("Failed to read artifact metadata for %s; inferring.", artifact_id)
        content_type, _ = mimetypes.guess_type(path.name)
        return ArtifactRef(
            artifact_id=artifact_id,
            name=path.name,
            kind="file",
            path=str(path),
            owner="unknown",
            size=path.stat().st_size,
            content_type=content_type,
            ttl_hours=self.file_ttl_hours,
        )

    def save_bytes(
        self,
        content: bytes,
        filename: str,
        subdir: str = "uploads",
        owner: str = "unknown",
        kind: str = "binary",
        labels: dict[str, str] | None = None,
    ) -> ArtifactRef:
        if len(content) > self.max_upload_bytes:
            raise ValueError(
                f"Upload exceeds {self.max_upload_bytes // (1024 * 1024)} MB limit"
            )
        suffix = Path(filename).suffix
        target_dir = self.storage_dir / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / f"{uuid4().hex}{suffix}"
        dest.write_bytes(content)
        content_type, _ = mimetypes.guess_type(dest.name)
        artifact = ArtifactRef(
            artifact_id=str(dest.relative_to(self.storage_dir)),
            name=dest.name,
            kind=kind,
            path=str(dest),
            owner=owner,
            size=len(content),
            content_type=content_type,
            labels=labels or {},
            ttl_hours=self.file_ttl_hours,
        )
        self._write_metadata(artifact)
        return artifact

    def save_file(
        self,
        src: Path,
        subdir: str = "outputs",
        owner: str = "unknown",
        kind: str = "file",
        labels: dict[str, str] | None = None,
    ) -> ArtifactRef:
        src = Path(src).expanduser().resolve()
        target_dir = self.storage_dir / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / f"{uuid4().hex}{src.suffix}"
        shutil.copy2(str(src), str(dest))
        content_type, _ = mimetypes.guess_type(dest.name)
        artifact = ArtifactRef(
            artifact_id=str(dest.relative_to(self.storage_dir)),
            name=dest.name,
            kind=kind,
            path=str(dest),
            owner=owner,
            size=dest.stat().st_size,
            content_type=content_type,
            labels=labels or {},
            ttl_hours=self.file_ttl_hours,
        )
        self._write_metadata(artifact)
        return artifact

    def save_output(
        self,
        src: Path,
        subdir: str = "outputs",
        owner: str = "unknown",
        kind: str = "output",
    ) -> ArtifactRef:
        return self.save_file(src, subdir=subdir, owner=owner, kind=kind)

    def get_artifact(self, artifact_id: str) -> ArtifactRef | None:
        try:
            path = self.resolve(artifact_id)
        except ValueError:
            return None
        if not path.is_file():
            return None
        return self._infer_artifact(path)

    def list_artifacts(self) -> list[ArtifactRef]:
        artifacts: list[ArtifactRef] = []
        for path in sorted(self.storage_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.is_relative_to(self.metadata_dir):
                continue
            artifacts.append(self._infer_artifact(path))
        return artifacts

    def delete_artifact(self, artifact_id: str) -> bool:
        artifact = self.get_artifact(artifact_id)
        if artifact is None:
            return False
        path = self.resolve(artifact_id)
        path.unlink(missing_ok=True)
        self._metadata_path(artifact_id).unlink(missing_ok=True)
        return True

    def cleanup_expired(self) -> int:
        with self._cleanup_lock:
            cutoff = time.time() - self._file_ttl_seconds
            deleted = 0
            for artifact in self.list_artifacts():
                path = self.resolve(artifact.artifact_id)
                if path.stat().st_mtime < cutoff:
                    if self.delete_artifact(artifact.artifact_id):
                        deleted += 1
            if deleted:
                logger.info("Cleanup removed %d expired artifact(s) from %s", deleted, self.storage_dir)
            return deleted
