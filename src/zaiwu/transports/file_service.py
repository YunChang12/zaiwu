"""Shared file transport helpers for Zaiwu service servers."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from zaiwu.platform.storage import (
    DEFAULT_FILE_TTL_HOURS,
    DEFAULT_MAX_UPLOAD_MB,
    DEFAULT_STORAGE_DIR,
    ArtifactStore,
)

logger = logging.getLogger(__name__)
PUBLIC_FILE_BASE_URL_ENV = "ZAIWU_PUBLIC_BASE_URL"


class FileService:
    """Manage files in a shared storage directory."""

    def __init__(
        self,
        storage_dir: str = DEFAULT_STORAGE_DIR,
        max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB,
        file_ttl_hours: float = DEFAULT_FILE_TTL_HOURS,
    ) -> None:
        self._store = ArtifactStore(storage_dir, max_upload_mb, file_ttl_hours)
        self.storage_dir = self._store.storage_dir
        self.max_upload_bytes = self._store.max_upload_bytes

    def resolve(self, file_id: str) -> Path:
        """Resolve a stored file reference to an absolute path."""
        return self._store.resolve(file_id)

    def save_output(self, src: Path, subdir: str = "outputs") -> str:
        """Copy an output file into shared storage and return its file_id."""
        return self._store.save_output(src, subdir=subdir, owner="services").artifact_id

    def list_files(self) -> list[dict[str, Any]]:
        """Return metadata for all files currently in storage."""
        return [
            {
                "file_id": artifact.artifact_id,
                "name": artifact.name,
                "size": artifact.size,
                "kind": artifact.kind,
                "owner": artifact.owner,
            }
            for artifact in self._store.list_artifacts()
        ]

    def delete_file(self, file_id: str) -> bool:
        """Delete a file by file_id."""
        return self._store.delete_artifact(file_id)


def register_http_routes(mcp: Any, svc: FileService) -> None:
    """Mount file upload/download routes on a FastMCP server."""
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response

    @mcp.custom_route("/health", methods=["GET"])
    async def _health(request: Request) -> Response:
        return JSONResponse({"ok": True, "storage_dir": str(svc.storage_dir)})

    @mcp.custom_route("/files", methods=["GET"])
    async def _list(request: Request) -> Response:
        return JSONResponse(svc.list_files())

    @mcp.custom_route("/files/{file_id:path}", methods=["DELETE"])
    async def _delete(request: Request) -> Response:
        file_id = request.path_params["file_id"]
        ok = svc.delete_file(file_id)
        return JSONResponse({"ok": ok, "file_id": file_id})

    @mcp.custom_route("/upload", methods=["POST"])
    async def _upload(request: Request) -> Response:
        filename = request.query_params.get("filename", "upload")
        body = await request.body()
        try:
            artifact = svc._store.save_bytes(
                body,
                filename=filename,
                subdir="uploads",
                owner="mcp-upload",
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=413)
        logger.info("Uploaded %s -> %s (%d bytes)", filename, artifact.artifact_id, len(body))
        return JSONResponse({"file_id": artifact.artifact_id, "size": len(body)})

    @mcp.custom_route("/download/{file_id:path}", methods=["GET"])
    async def _download(request: Request) -> Response:
        file_id = request.path_params["file_id"]
        try:
            fp = svc.resolve(file_id)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if not fp.is_file():
            return JSONResponse({"error": f"File not found: {file_id}"}, status_code=404)
        data = fp.read_bytes()
        return Response(
            content=data,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename=\"{fp.name}\"'},
        )


def register_file_tools(mcp: Any, svc: FileService, http_url: str | None = None) -> None:
    """Register file helper tools on a FastMCP server."""
    public_http_url = os.environ.get(PUBLIC_FILE_BASE_URL_ENV, "").strip() or http_url
    if public_http_url:
        public_http_url = public_http_url.rstrip("/")

    @mcp.tool()
    def file_info() -> dict[str, Any]:
        """Return file service configuration and endpoint URLs."""
        if public_http_url:
            return {
                "storage_dir": str(svc.storage_dir),
                "upload_url": f"{public_http_url}/upload",
                "download_url_prefix": f"{public_http_url}/download",
                "file_list_url": f"{public_http_url}/files",
                "note": (
                    "Upload via POST to upload_url?filename=<name> (raw body). "
                    "Use the returned file_id in MCP tool calls."
                ),
            }
        return {
            "storage_dir": str(svc.storage_dir),
            "upload_url": None,
            "note": "File HTTP server is not running (stdio mode).",
        }

    @mcp.tool()
    def file_list() -> list[dict[str, Any]]:
        """List all files currently stored in the file service."""
        return svc.list_files()

    @mcp.tool()
    def file_delete(file_id: str) -> dict[str, Any]:
        """Delete a stored file by its file_id."""
        ok = svc.delete_file(file_id)
        return {"ok": ok, "file_id": file_id}


__all__ = ["FileService", "register_file_tools", "register_http_routes"]
