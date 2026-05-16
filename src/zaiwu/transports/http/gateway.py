"""Stdlib HTTP gateway exposing platform resources."""
from __future__ import annotations

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from zaiwu.platform.config import DEFAULT_CONFIG_PATH, DEFAULT_SERVICE_DOMAIN, load_layered_config, read_config_section, write_config_section
from zaiwu.platform.models import ExecutionContext, JobSpec
from zaiwu.platform.observability import build_health_report, configure_logging
from zaiwu.platform.storage import ArtifactStore
from zaiwu.platform.jobs.manager import JobManager
from zaiwu.platform.registry import ServiceRegistry, build_default_registry
from zaiwu.platform.runtime import (
    read_gpu_metrics,
    read_worker_log,
    restart_supervised_worker,
    stop_supervised_worker,
)
from zaiwu.platform.service_manager import (
    DEFAULT_RUN_GROUP,
    service_panel_items,
    start_registered_service,
)

logger = logging.getLogger(__name__)


class GatewayApplication:
    """Framework-agnostic request dispatcher for JSON APIs."""

    def __init__(
        self,
        registry: ServiceRegistry,
        jobs: JobManager,
        artifacts: ArtifactStore,
        owner: str = "team-infra",
        worker_run_root: str = "/tmp/zaiwu/runs",
        worker_refresh_seconds: float = 5.0,
        worker_run_group: str = DEFAULT_RUN_GROUP,
        config_path: str | None = None,
        environment: str | None = None,
    ) -> None:
        self.registry = registry
        self.jobs = jobs
        self.artifacts = artifacts
        self.owner = owner
        self.worker_run_root = Path(worker_run_root).expanduser()
        self.worker_refresh_seconds = max(1.0, float(worker_refresh_seconds))
        self.worker_run_group = worker_run_group
        self.config_path = config_path
        self.environment = environment

        self.jobs.register_handler("registry.snapshot", self._handle_registry_snapshot)
        self.jobs.register_handler("artifacts.cleanup", self._handle_artifact_cleanup)

    def _response(self, status: int, payload: Any) -> tuple[int, dict[str, str], bytes]:
        body = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True).encode("utf-8")
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Content-Length": str(len(body)),
        }
        return status, headers, body

    def _html_response(self, status: int, html: str) -> tuple[int, dict[str, str], bytes]:
        body = html.encode("utf-8")
        headers = {
            "Content-Type": "text/html; charset=utf-8",
            "Content-Length": str(len(body)),
        }
        return status, headers, body

    def _bytes_response(
        self,
        status: int,
        payload: bytes,
        *,
        content_type: str = "application/octet-stream",
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        headers = {
            "Content-Type": content_type,
            "Content-Length": str(len(payload)),
        }
        if extra_headers:
            headers.update(extra_headers)
        return status, headers, payload

    def _decode_json_body(self, body: bytes) -> dict[str, Any]:
        try:
            payload = json.loads(body.decode("utf-8") or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def _read_single_query_value(self, query: dict[str, list[str]], key: str, default: str = "") -> str:
        values = query.get(key, [])
        if not values:
            return default
        return str(values[0])

    def _worker_target_from_payload(self, payload: dict[str, Any]) -> tuple[str, str, str | None]:
        label = str(payload.get("label") or "").strip()
        run_group = str(payload.get("run_group") or ".").strip() or "."
        service_id = payload.get("service_id")
        if isinstance(service_id, str) and service_id.strip():
            return run_group, label or service_id.split(".", 1)[-1], service_id.strip()
        if not label:
            raise ValueError("Missing required field: label")
        return run_group, label, None

    def _handle_registry_snapshot(self, spec: JobSpec, _: ExecutionContext) -> dict[str, Any]:
        return {
            "service_count": len(self.registry.list_services()),
            "catalog": self.registry.catalog_snapshot(),
            "requested_by": spec.requested_by,
        }

    def _handle_artifact_cleanup(self, spec: JobSpec, _: ExecutionContext) -> dict[str, Any]:
        return {
            "deleted": self.artifacts.cleanup_expired(),
            "requested_by": spec.requested_by,
        }

    def _health_payload(self) -> dict[str, Any]:
        workers = self._workers_payload()
        gpu = workers.get("gpu", {})
        checks = [
            {"name": "registry", "ok": bool(self.registry.list_services())},
            {"name": "artifacts", "ok": self.artifacts.storage_dir.exists()},
            {
                "name": "jobs",
                "ok": True,
                "handlers": sorted(set(self.jobs.available_handlers()) | set(self.registry.list_job_handlers())),
            },
            {
                "name": "workers",
                "ok": True,
                "total": workers["summary"]["total"],
                "running": workers["summary"]["running"],
            },
        ]
        return build_health_report(
            service_id="zaiwu.gateway",
            owner=self.owner,
            checks=checks,
            extras={
                "service_count": len(self.registry.list_services()),
                "worker_run_root": str(self.worker_run_root),
                "gpu_available": bool(gpu.get("available")),
                "gpu_count": len(gpu.get("items", [])) if isinstance(gpu, dict) else 0,
            },
        )

    def _resolve_service_descriptor(self, service_name: str, service_id: str | None = None) -> Any:
        if service_id:
            descriptor = self.registry.get_service(service_id)
            if descriptor is not None:
                return descriptor
        direct = self.registry.get_service(f"{DEFAULT_SERVICE_DOMAIN}.{service_name}")
        if direct is not None:
            return direct
        for descriptor in self.registry.iter_launchable_services(domain=DEFAULT_SERVICE_DOMAIN):
            if descriptor.service_id.endswith(f".{service_name}"):
                return descriptor
        raise FileNotFoundError(f"Unknown service: {service_name}")

    def _service_config_payload(self, service_name: str, service_id: str | None = None) -> dict[str, Any]:
        descriptor = self._resolve_service_descriptor(service_name, service_id)
        section = f"{DEFAULT_SERVICE_DOMAIN}.{service_name}"
        config_path = self.config_path or DEFAULT_CONFIG_PATH
        return {
            "config_path": str(Path(config_path).expanduser()),
            "domain": DEFAULT_SERVICE_DOMAIN,
            "section": section,
            "service": service_name,
            "service_id": descriptor.service_id,
            "values": read_config_section(self.config_path, section),
            "effective_values": load_layered_config(
                self.config_path,
                DEFAULT_SERVICE_DOMAIN,
                service=service_name,
                environment=self.environment,
            ),
            "config_schema": [item.to_dict() for item in descriptor.config_schema],
        }

    def _service_details_payload(self, service_id: str) -> dict[str, Any] | None:
        descriptor = self.registry.get_service(service_id)
        if descriptor is None:
            return None
        runtime = descriptor.runtime.to_dict() if descriptor.runtime is not None else None
        dependencies = sorted((descriptor.runtime.dependency_url_args or {}).keys()) if descriptor.runtime is not None else []
        return {
            "service_name": descriptor.service_id.split(".", 1)[1],
            "owner": descriptor.owner,
            "version": descriptor.version,
            "summary": descriptor.summary,
            "tags": list(descriptor.tags),
            "exposes": list(descriptor.exposes),
            "resource_profile": descriptor.resource_profile.to_dict(),
            "config_schema": [item.to_dict() for item in descriptor.config_schema],
            "health_checks": [item.to_dict() for item in descriptor.health_checks],
            "artifact_capabilities": descriptor.artifact_capabilities.to_dict(),
            "job_handlers": [
                {
                    "name": capability.name,
                    "handler": f"{descriptor.service_id}.{capability.name}",
                    "async_supported": capability.async_supported,
                    "result_kind": capability.result_kind,
                    "notes": capability.notes,
                }
                for capability in descriptor.job_capabilities
            ],
            "mcp_tools": [
                {
                    "source_name": source_name,
                    "tool_name": tool_name,
                }
                for source_name, tool_name in sorted((descriptor.runtime.tool_rename or {}).items())
            ]
            if descriptor.runtime is not None
            else [],
            "models": [model.to_dict() for model in descriptor.models],
            "runtime": runtime,
            "dependency_ids": dependencies,
            "endpoints": [endpoint.to_dict() for endpoint in descriptor.endpoints],
        }

    def _workers_payload(self) -> dict[str, Any]:
        raw_items = service_panel_items(
            registry=self.registry,
            config_path=self.config_path,
            environment=self.environment,
            run_root=str(self.worker_run_root),
            run_group=self.worker_run_group,
        )
        items: list[dict[str, Any]] = []
        for raw_item in raw_items:
            item = dict(raw_item)
            service_id = item.get("service_id")
            if isinstance(service_id, str) and service_id:
                item["details"] = self._service_details_payload(service_id)
            else:
                item["details"] = None
            items.append(item)
        summary = {
            "total": len(items),
            "running": 0,
            "backoff": 0,
            "starting": 0,
            "stopped": 0,
            "unstarted": 0,
            "orphaned": 0,
            "failed": 0,
            "other": 0,
            "ready": 0,
            "worker_alive": 0,
            "supervisor_alive": 0,
        }
        for item in items:
            status = str(item.get("status", "other"))
            if status in summary:
                summary[status] += 1
            else:
                summary["other"] += 1
            if item.get("ready"):
                summary["ready"] += 1
            if item.get("worker_alive"):
                summary["worker_alive"] += 1
            if item.get("supervisor_alive"):
                summary["supervisor_alive"] += 1

        gpu = read_gpu_metrics()

        return {
            "run_root": str(self.worker_run_root),
            "run_group": self.worker_run_group,
            "run_root_exists": self.worker_run_root.exists(),
            "refresh_seconds": self.worker_refresh_seconds,
            "api": {
                "workers_endpoint": "/api/v1/workers",
                "worker_logs_endpoint": "/api/v1/workers/logs",
                "worker_actions": {
                    "start": "/api/v1/workers/actions/start",
                    "stop": "/api/v1/workers/actions/stop",
                    "restart": "/api/v1/workers/actions/restart",
                },
                "services_endpoint": "/api/v1/services",
                "jobs_endpoint": "/api/v1/jobs",
                "job_status_template": "/api/v1/jobs/{job_id}",
                "job_cancel_template": "/api/v1/jobs/{job_id}/cancel",
                "config_service_template": "/api/v1/config/services/{service_name}",
                "upload_endpoint": "/upload",
                "download_template": "/download/{file_id}",
                "files_endpoint": "/files",
                "artifact_metadata_template": "/api/v1/artifacts/{artifact_id}",
            },
            "gpu": gpu,
            "summary": summary,
            "items": items,
        }

    def _worker_dashboard_html(self) -> str:
        bootstrap_json = json.dumps(self._workers_payload(), ensure_ascii=True).replace("</", "<\\/")
        config_json = json.dumps(
            {
                "endpoint": "/api/v1/workers",
                "logsEndpoint": "/api/v1/workers/logs",
                "configEndpoint": "/api/v1/config/services",
                "startEndpoint": "/api/v1/workers/actions/start",
                "stopEndpoint": "/api/v1/workers/actions/stop",
                "restartEndpoint": "/api/v1/workers/actions/restart",
                "refreshSeconds": self.worker_refresh_seconds,
            },
            ensure_ascii=True,
        ).replace("</", "<\\/")
        from zaiwu.transports.http.worker_dashboard import render_worker_dashboard

        return render_worker_dashboard(
            bootstrap_json=bootstrap_json,
            config_json=config_json,
            refresh_seconds=self.worker_refresh_seconds,
            worker_run_root=str(self.worker_run_root),
        )

    def handle_request(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, str], bytes]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)

        if method == "GET" and path in {"/healthz", "/readyz"}:
            return self._response(200, self._health_payload())

        if method == "GET" and path == "/workers":
            return self._html_response(200, self._worker_dashboard_html())

        if method == "POST" and path == "/upload":
            filename = self._read_single_query_value(query, "filename", "upload")
            try:
                artifact = self.artifacts.save_bytes(
                    body,
                    filename=filename,
                    subdir="uploads",
                    owner="gateway-upload",
                    kind="binary",
                )
            except ValueError as exc:
                return self._response(413, {"error": str(exc)})
            return self._response(200, {"file_id": artifact.artifact_id, "size": len(body)})

        if method == "GET" and path == "/files":
            return self._response(
                200,
                {
                    "items": [
                        {
                            "file_id": artifact.artifact_id,
                            "name": artifact.name,
                            "size": artifact.size,
                            "kind": artifact.kind,
                            "owner": artifact.owner,
                        }
                        for artifact in self.artifacts.list_artifacts()
                    ]
                },
            )

        if method == "DELETE" and path.startswith("/files/"):
            artifact_id = unquote(path.split("/files/", 1)[1])
            return self._response(200, {"ok": self.artifacts.delete_artifact(artifact_id), "file_id": artifact_id})

        if method == "GET" and path.startswith("/download/"):
            artifact_id = unquote(path.split("/download/", 1)[1])
            artifact = self.artifacts.get_artifact(artifact_id)
            if artifact is None:
                return self._response(404, {"error": f"Unknown artifact: {artifact_id}"})
            payload = Path(artifact.path).read_bytes()
            return self._bytes_response(
                200,
                payload,
                content_type=artifact.content_type or "application/octet-stream",
                extra_headers={"Content-Disposition": f'attachment; filename="{artifact.name}"'},
            )

        if method == "GET" and path == "/api/v1/services":
            return self._response(200, {"items": self.registry.catalog_snapshot()})

        if method == "GET" and path == "/api/v1/workers":
            return self._response(200, self._workers_payload())

        if method == "GET" and path.startswith("/api/v1/config/services/"):
            service_name = unquote(path.split("/api/v1/config/services/", 1)[1]).strip("/")
            if not service_name:
                return self._response(400, {"error": "Missing service name"})
            try:
                payload = self._service_config_payload(service_name)
            except FileNotFoundError as exc:
                return self._response(404, {"error": str(exc)})
            return self._response(200, payload)

        if method == "POST" and path.startswith("/api/v1/config/services/"):
            service_name = unquote(path.split("/api/v1/config/services/", 1)[1]).strip("/")
            if not service_name:
                return self._response(400, {"error": "Missing service name"})
            try:
                payload = self._decode_json_body(body)
                values = payload.get("values")
                if not isinstance(values, dict):
                    raise ValueError("Missing required field: values")
                _ = self._resolve_service_descriptor(service_name, payload.get("service_id") if isinstance(payload.get("service_id"), str) else None)
                path_written, _saved = write_config_section(self.config_path, f"{DEFAULT_SERVICE_DOMAIN}.{service_name}", values)
                response_payload = self._service_config_payload(service_name, payload.get("service_id") if isinstance(payload.get("service_id"), str) else None)
                response_payload["config_path"] = str(path_written)
                if payload.get("restart"):
                    run_group = str(payload.get("run_group") or self.worker_run_group)
                    try:
                        response_payload["restart"] = restart_supervised_worker(
                            str(self.worker_run_root),
                            run_group,
                            service_name,
                        )
                    except FileNotFoundError as exc:
                        response_payload["restart"] = {"ok": False, "error": str(exc)}
            except ValueError as exc:
                return self._response(400, {"error": str(exc)})
            except FileNotFoundError as exc:
                return self._response(404, {"error": str(exc)})
            return self._response(200, response_payload)

        if method == "GET" and path == "/api/v1/workers/logs":
            run_group = self._read_single_query_value(query, "run_group", ".")
            label = self._read_single_query_value(query, "label", "")
            kind = self._read_single_query_value(query, "kind", "worker")
            max_bytes_raw = self._read_single_query_value(query, "max_bytes", "32768")
            if not label:
                return self._response(400, {"error": "Missing required query parameter: label"})
            try:
                max_bytes = max(1024, min(int(max_bytes_raw), 512 * 1024))
            except ValueError:
                return self._response(400, {"error": "max_bytes must be an integer"})
            try:
                payload = read_worker_log(
                    str(self.worker_run_root),
                    run_group,
                    label,
                    kind=kind,
                    max_bytes=max_bytes,
                )
            except FileNotFoundError as exc:
                return self._response(404, {"error": str(exc)})
            except ValueError as exc:
                return self._response(400, {"error": str(exc)})
            return self._response(200, payload)

        if method == "POST" and path == "/api/v1/workers/actions/stop":
            try:
                payload = self._decode_json_body(body)
                run_group, label, _service_id = self._worker_target_from_payload(payload)
                result = stop_supervised_worker(
                    str(self.worker_run_root),
                    run_group,
                    label,
                )
            except ValueError as exc:
                return self._response(400, {"error": str(exc)})
            except FileNotFoundError as exc:
                return self._response(404, {"error": str(exc)})
            return self._response(200, result)

        if method == "POST" and path == "/api/v1/workers/actions/restart":
            try:
                payload = self._decode_json_body(body)
                run_group, label, _service_id = self._worker_target_from_payload(payload)
                result = restart_supervised_worker(
                    str(self.worker_run_root),
                    run_group,
                    label,
                )
            except ValueError as exc:
                return self._response(400, {"error": str(exc)})
            except FileNotFoundError as exc:
                return self._response(404, {"error": str(exc)})
            return self._response(200, result)

        if method == "POST" and path == "/api/v1/workers/actions/start":
            try:
                payload = self._decode_json_body(body)
                run_group, label, service_id = self._worker_target_from_payload(payload)
                target_service_id = service_id or f"{DEFAULT_SERVICE_DOMAIN}.{label}"
                result = start_registered_service(
                    target_service_id,
                    registry=self.registry,
                    config_path=self.config_path,
                    environment=self.environment,
                    run_root=str(self.worker_run_root),
                    run_group=run_group,
                )
            except ValueError as exc:
                return self._response(400, {"error": str(exc)})
            except FileNotFoundError as exc:
                return self._response(404, {"error": str(exc)})
            return self._response(200, result)

        if method == "GET" and path.startswith("/api/v1/services/"):
            service_id = unquote(path.split("/api/v1/services/", 1)[1])
            descriptor = self.registry.get_service(service_id)
            if descriptor is None:
                return self._response(404, {"error": f"Unknown service: {service_id}"})
            return self._response(200, descriptor.to_dict())

        if method == "GET" and path == "/api/v1/jobs":
            return self._response(200, {"items": [job.to_dict() for job in self.jobs.list_jobs()]})

        if method == "POST" and path == "/api/v1/jobs":
            try:
                payload = json.loads(body.decode("utf-8") or "{}")
            except json.JSONDecodeError as exc:
                return self._response(400, {"error": f"Invalid JSON body: {exc}"})
            handler = payload.get("handler")
            if not handler:
                return self._response(400, {"error": "Missing required field: handler"})
            spec = JobSpec(
                handler=handler,
                payload=payload.get("payload", {}),
                requested_by=payload.get("requested_by", "gateway"),
                labels=payload.get("labels", {}),
            )
            try:
                execution_context = ExecutionContext(target="local", labels=payload.get("execution_labels", {}))
                if handler in self.jobs.available_handlers():
                    record = self.jobs.submit(spec, execution_context=execution_context)
                elif self.registry.supports_job_handler(handler):
                    record = self.jobs.submit(spec, execution_context=execution_context, enqueue_only=True)
                else:
                    raise KeyError(f"Unknown job handler: {handler}")
            except KeyError as exc:
                return self._response(404, {"error": str(exc)})
            return self._response(202, record.to_dict())

        if method == "GET" and path.startswith("/api/v1/jobs/"):
            job_id = unquote(path.split("/api/v1/jobs/", 1)[1])
            record = self.jobs.get_job(job_id)
            if record is None:
                return self._response(404, {"error": f"Unknown job: {job_id}"})
            return self._response(200, record.to_dict())

        if method == "POST" and path.startswith("/api/v1/jobs/") and path.endswith("/cancel"):
            job_id = unquote(path[len("/api/v1/jobs/") : -len("/cancel")]).strip("/")
            if not self.jobs.cancel_job(job_id):
                return self._response(404, {"error": f"Job not cancellable: {job_id}"})
            record = self.jobs.get_job(job_id)
            return self._response(200, record.to_dict() if record else {"ok": True})

        if method == "GET" and path == "/api/v1/artifacts":
            return self._response(
                200,
                {"items": [artifact.to_dict() for artifact in self.artifacts.list_artifacts()]},
            )

        if method == "GET" and path.startswith("/api/v1/artifacts/"):
            artifact_id = unquote(path.split("/api/v1/artifacts/", 1)[1])
            artifact = self.artifacts.get_artifact(artifact_id)
            if artifact is None:
                return self._response(404, {"error": f"Unknown artifact: {artifact_id}"})
            return self._response(200, artifact.to_dict())

        if method == "GET" and path == "/api/v1/models":
            return self._response(200, {"items": [model.to_dict() for model in self.registry.list_models()]})

        if method == "GET" and path == "/api/v1/runtimes":
            return self._response(200, {"items": self.registry.runtime_summary()})

        if method == "GET" and path == "/api/v1/handlers":
            handlers = sorted(set(self.jobs.available_handlers()) | set(self.registry.list_job_handlers()))
            return self._response(200, {"items": handlers})

        if method == "GET" and path == "/api/v1/owners":
            return self._response(200, self.registry.list_owners())

        return self._response(404, {"error": f"Unsupported route: {method} {path}", "query": query})


def create_gateway_application(
    config_path: str | None = None,
    environment: str | None = None,
) -> GatewayApplication:
    cfg = load_layered_config(config_path, "gateway", environment=environment)
    storage_dir = cfg.get("artifact_storage_dir", cfg.get("storage_dir", "/tmp/zaiwu/files"))
    registry = build_default_registry()
    jobs = JobManager(state_dir=cfg.get("job_state_dir", "/tmp/zaiwu/jobs"))
    artifacts = ArtifactStore(
        storage_dir=storage_dir,
        max_upload_mb=int(cfg.get("max_upload_mb", 500)),
        file_ttl_hours=float(cfg.get("file_ttl_hours", 24)),
    )
    return GatewayApplication(
        registry=registry,
        jobs=jobs,
        artifacts=artifacts,
        worker_run_root=cfg.get("worker_run_root", "/tmp/zaiwu/runs"),
        worker_refresh_seconds=float(cfg.get("worker_refresh_seconds", 5)),
        worker_run_group=str(cfg.get("worker_run_group", DEFAULT_RUN_GROUP)),
        config_path=config_path,
        environment=environment,
    )


def resolve_gateway_bind(
    config_path: str | None = None,
    environment: str | None = None,
    *,
    host_override: str | None = None,
    port_override: int | None = None,
) -> tuple[str, int]:
    cfg = load_layered_config(config_path, "gateway", environment=environment)
    host = host_override or str(cfg.get("host") or "127.0.0.1")
    raw_port = port_override if port_override is not None else cfg.get("port", 8181)
    try:
        port = int(raw_port)
    except (TypeError, ValueError):
        port = 8181
    return host, port


class _GatewayRequestHandler(BaseHTTPRequestHandler):
    app: GatewayApplication

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def _dispatch(self, method: str) -> None:
        content_length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(content_length) if content_length else b""
        status, headers, payload = self.app.handle_request(method, self.path, body)
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Zaiwu API gateway.")
    parser.add_argument("--config", default=None, help="Path to zaiwu config file.")
    parser.add_argument("--environment", default=None, help="Optional environment override.")
    parser.add_argument("--host", default=None, help="Listen host. Defaults to gateway.global.host or 127.0.0.1.")
    parser.add_argument("--port", type=int, default=None, help="Listen port. Defaults to gateway.global.port or 8181.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    app = create_gateway_application(args.config, args.environment)
    host, port = resolve_gateway_bind(
        args.config,
        args.environment,
        host_override=args.host,
        port_override=args.port,
    )
    _GatewayRequestHandler.app = app
    server = ThreadingHTTPServer((host, port), _GatewayRequestHandler)
    logger.info("Gateway listening on http://%s:%d", host, port)
    server.serve_forever()


if __name__ == "__main__":
    main()
