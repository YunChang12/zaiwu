"""Service discovery, launch planning, and autostart orchestration."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from zaiwu.platform.config import DEFAULT_CONFIG_PATH, DEFAULT_SERVICE_DOMAIN, load_layered_config
from zaiwu.platform.model_paths import service_required_config_available
from zaiwu.platform.registry import ServiceRegistry, build_default_registry
from zaiwu.platform.runtime import (
    discover_supervisor_states,
    find_free_port,
    is_process_running,
    launch_supervisor_process,
    load_supervisor_state,
    wait_for_supervisor_start,
)
from zaiwu.transports.file_service import PUBLIC_FILE_BASE_URL_ENV

logger = logging.getLogger(__name__)

DEFAULT_RUN_ROOT = "/tmp/zaiwu/runs"
DEFAULT_RUN_GROUP = "services"


def _run_dir(run_root: str = DEFAULT_RUN_ROOT, run_group: str = DEFAULT_RUN_GROUP) -> Path:
    root = Path(run_root).expanduser()
    if run_group in {"", "."}:
        return root
    return root / run_group


def _log_dir(run_root: str = DEFAULT_RUN_ROOT, run_group: str = DEFAULT_RUN_GROUP) -> Path:
    return _run_dir(run_root, run_group) / "logs"


def _service_name(service_id: str) -> str:
    return service_id.split(".", 1)[1]


def _service_args_path(run_root: str, run_group: str, service_name: str) -> Path:
    return _run_dir(run_root, run_group) / f"{service_name}.args"


def _extract_port_from_args(args_list: list[str]) -> int | None:
    for idx, token in enumerate(args_list):
        if token == "--port" and idx + 1 < len(args_list):
            try:
                return int(args_list[idx + 1])
            except ValueError:
                return None
        if token.startswith("--port="):
            try:
                return int(token.split("=", 1)[1])
            except ValueError:
                return None
    return None


def _load_service_config(config_path: str | None, service_name: str, environment: str | None = None) -> dict[str, Any]:
    return load_layered_config(config_path, DEFAULT_SERVICE_DOMAIN, service=service_name, environment=environment)


def should_autostart_service(
    descriptor: Any,
    *,
    config_path: str | None = None,
    environment: str | None = None,
) -> bool:
    service_name = _service_name(descriptor.service_id)
    cfg = _load_service_config(config_path, service_name, environment)
    domain_cfg = load_layered_config(config_path, DEFAULT_SERVICE_DOMAIN, environment=environment)
    policy = str(cfg.get("autostart_policy") or domain_cfg.get("autostart_policy") or "manual").strip().lower()

    explicit = cfg.get("autostart")
    if explicit is not None:
        return bool(explicit)

    if policy in {"manual", "disabled", "off"}:
        return False

    runtime = descriptor.runtime
    required_key = runtime.required_config_key if runtime is not None else None
    if policy in {"always", "on"}:
        if required_key:
            return service_required_config_available(
                service_name,
                required_key,
                cfg.get(required_key),
                config_path=config_path,
                environment=environment,
            )
        return bool(cfg.get("enabled", True))

    if required_key:
        return service_required_config_available(
            service_name,
            required_key,
            cfg.get(required_key),
            config_path=config_path,
            environment=environment,
        )
    return bool(cfg.get("enabled", False))


def _existing_ports(states: list[dict[str, Any]]) -> dict[str, int]:
    ports: dict[str, int] = {}
    for state in states:
        if not state.get("supervisor_alive") and not state.get("worker_alive"):
            continue
        label = state.get("label")
        args = state.get("args")
        if not isinstance(label, str) or not isinstance(args, list):
            continue
        port = _extract_port_from_args([str(item) for item in args])
        if port is not None:
            ports[f"{DEFAULT_SERVICE_DOMAIN}.{label}"] = port
    return ports


def _build_start_args(
    descriptor: Any,
    *,
    config_path: str | None,
    environment: str | None,
    allocated_ports: dict[str, int],
) -> tuple[list[str], int | None, str | None]:
    service_name = _service_name(descriptor.service_id)
    cfg = _load_service_config(config_path, service_name, environment)
    runtime = descriptor.runtime
    if runtime is None:
        raise ValueError(f"Service {descriptor.service_id} has no runtime.")

    start_args = [str(value) for value in cfg.get("start_args", [])] if isinstance(cfg.get("start_args"), list) else []
    if start_args:
        ready_port = _extract_port_from_args(start_args)
        return start_args, ready_port, cfg.get("venv") if isinstance(cfg.get("venv"), str) else None

    host = str(cfg.get("host") or "127.0.0.1")
    storage_dir = str(cfg.get("storage_dir") or "/tmp/zaiwu/files")
    preferred_port = cfg.get("port") or runtime.default_internal_port
    ready_port = None
    if isinstance(preferred_port, int):
        ready_port = preferred_port
    elif isinstance(preferred_port, str) and preferred_port.isdigit():
        ready_port = int(preferred_port)

    if ready_port is None:
        start_at = max(19001, max(allocated_ports.values(), default=19000) + 1)
        ready_port = find_free_port(start_at)
    else:
        ready_port = find_free_port(int(ready_port), search_window=50)

    args = [
        "--config",
        str(Path(config_path or DEFAULT_CONFIG_PATH).expanduser()),
        "--port",
        str(ready_port),
        "--host",
        host,
        "--storage-dir",
        storage_dir,
    ]
    for dependency_id, arg_name in runtime.dependency_url_args.items():
        dependency_port = allocated_ports.get(dependency_id)
        if dependency_port is None:
            raise ValueError(f"Service {descriptor.service_id} requires dependency {dependency_id} to be running.")
        args.extend([arg_name, f"http://127.0.0.1:{dependency_port}/sse"])

    venv = cfg.get("venv") if isinstance(cfg.get("venv"), str) else None
    return args, ready_port, venv


def start_registered_service(
    service_id: str,
    *,
    registry: ServiceRegistry | None = None,
    config_path: str | None = None,
    environment: str | None = None,
    run_root: str = DEFAULT_RUN_ROOT,
    run_group: str = DEFAULT_RUN_GROUP,
    allocated_ports: dict[str, int] | None = None,
    _starting: set[str] | None = None,
) -> dict[str, Any]:
    reg = registry or build_default_registry()
    descriptor = reg.get_service(service_id)
    if descriptor is None:
        raise FileNotFoundError(f"Unknown service: {service_id}")
    if descriptor.runtime is None:
        raise ValueError(f"Service {service_id} has no runtime.")

    starting = _starting or set()
    if service_id in starting:
        raise ValueError(f"Cyclic dependency while starting {service_id}")
    starting.add(service_id)

    service_name = _service_name(service_id)
    run_dir = _run_dir(run_root, run_group)
    log_dir = _log_dir(run_root, run_group)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    state = load_supervisor_state(str(run_dir), service_name)
    if state is not None and state.get("supervisor_alive"):
        args = state.get("args") if isinstance(state.get("args"), list) else []
        if allocated_ports is not None:
            port = _extract_port_from_args([str(item) for item in args])
            if port is not None:
                allocated_ports[service_id] = port
        starting.discard(service_id)
        return {"ok": True, "status": "already_running", "service_id": service_id, "state": state}

    ports = allocated_ports if allocated_ports is not None else {}
    if not ports:
        ports.update(_existing_ports(discover_supervisor_states(str(run_root))))

    for dependency_id in descriptor.runtime.dependency_url_args:
        if dependency_id in ports:
            continue
        dependency_descriptor = reg.get_service(dependency_id)
        if dependency_descriptor is None:
            raise ValueError(f"Missing dependency descriptor: {dependency_id}")
        dep_result = start_registered_service(
            dependency_id,
            registry=reg,
            config_path=config_path,
            environment=environment,
            run_root=run_root,
            run_group=run_group,
            allocated_ports=ports,
            _starting=starting,
        )
        dep_state = dep_result.get("state")
        if isinstance(dep_state, dict):
            args = dep_state.get("args") if isinstance(dep_state.get("args"), list) else []
            port = _extract_port_from_args([str(item) for item in args])
            if port is not None:
                ports[dependency_id] = port

    start_args, ready_port, venv = _build_start_args(
        descriptor,
        config_path=config_path,
        environment=environment,
        allocated_ports=ports,
    )
    launch_cfg = _load_service_config(config_path, service_name, environment)
    _service_args_path(run_root, run_group, service_name).write_text(
        json.dumps(start_args, ensure_ascii=True),
        encoding="utf-8",
    )

    proc = launch_supervisor_process(
        env={
            **os.environ.copy(),
            **(
                {
                    PUBLIC_FILE_BASE_URL_ENV: str(launch_cfg.get("public_base_url")).rstrip("/"),
                }
                if isinstance(launch_cfg.get("public_base_url"), str) and str(launch_cfg.get("public_base_url")).strip()
                else {}
            ),
        },
        label=service_name,
        module=descriptor.runtime.module,
        args=start_args,
        run_dir=str(run_dir),
        log_dir=str(log_dir),
        ready_port=ready_port,
        venv=venv,
        cwd=str(Path(__file__).resolve().parents[3]),
    )
    launched_state = wait_for_supervisor_start(str(run_dir), service_name, timeout=8.0)
    if allocated_ports is not None and ready_port is not None:
        allocated_ports[service_id] = ready_port
    starting.discard(service_id)
    return {
        "ok": proc.poll() is None or bool(launched_state and launched_state.get("supervisor_alive")),
        "status": "started",
        "service_id": service_id,
        "state": launched_state,
    }


def reconcile_services(
    *,
    registry: ServiceRegistry | None = None,
    config_path: str | None = None,
    environment: str | None = None,
    run_root: str = DEFAULT_RUN_ROOT,
    run_group: str = DEFAULT_RUN_GROUP,
) -> dict[str, Any]:
    reg = registry or build_default_registry()
    desired = [
        descriptor
        for descriptor in reg.iter_launchable_services(domain=DEFAULT_SERVICE_DOMAIN)
        if should_autostart_service(descriptor, config_path=config_path, environment=environment)
    ]
    current_states = discover_supervisor_states(str(run_root))
    allocated_ports = _existing_ports(current_states)
    started: list[str] = []
    already_running: list[str] = []
    failed: list[dict[str, str]] = []

    for descriptor in desired:
        service_id = descriptor.service_id
        try:
            result = start_registered_service(
                service_id,
                registry=reg,
                config_path=config_path,
                environment=environment,
                run_root=run_root,
                run_group=run_group,
                allocated_ports=allocated_ports,
            )
        except Exception as exc:
            failed.append({"service_id": service_id, "error": str(exc)})
            continue
        if result.get("status") == "already_running":
            already_running.append(service_id)
        else:
            started.append(service_id)

    return {
        "desired": [descriptor.service_id for descriptor in desired],
        "started": started,
        "already_running": already_running,
        "failed": failed,
    }


def service_panel_items(
    *,
    registry: ServiceRegistry | None = None,
    config_path: str | None = None,
    environment: str | None = None,
    run_root: str = DEFAULT_RUN_ROOT,
    run_group: str = DEFAULT_RUN_GROUP,
) -> list[dict[str, Any]]:
    reg = registry or build_default_registry()
    state_items = {
        str(item.get("label")): dict(item)
        for item in discover_supervisor_states(str(run_root))
        if item.get("run_group") == run_group and isinstance(item.get("label"), str)
    }
    matched_labels: set[str] = set()

    items: list[dict[str, Any]] = []
    for descriptor in reg.iter_launchable_services(domain=DEFAULT_SERVICE_DOMAIN):
        service_name = _service_name(descriptor.service_id)
        item = state_items.get(service_name)
        cfg = _load_service_config(config_path, service_name, environment)
        if item is None:
            item = {
                "label": service_name,
                "run_group": run_group,
                "run_dir": str(_run_dir(run_root, run_group)),
                "status": "unstarted",
                "ready": False,
                "worker_alive": False,
                "supervisor_alive": False,
                "args": [],
            }
        else:
            matched_labels.add(service_name)
        item["service_id"] = descriptor.service_id
        item["module"] = descriptor.runtime.module if descriptor.runtime is not None else item.get("module")
        item["summary"] = descriptor.summary
        item["auto_discovered"] = bool(descriptor.metadata.get("discovered"))
        item["autostart_enabled"] = should_autostart_service(descriptor, config_path=config_path, environment=environment)
        item["config_present"] = bool(cfg)
        items.append(item)

    for label, item in sorted(state_items.items()):
        if label in matched_labels:
            continue
        item["service_id"] = item.get("service_id")
        item["summary"] = item.get("summary") or "Unregistered or orphaned worker process."
        item["auto_discovered"] = False
        item["autostart_enabled"] = False
        item["config_present"] = False
        if item.get("status") not in {"running", "starting", "backoff", "stopped", "failed"}:
            item["status"] = "orphaned"
        items.append(item)

    items.sort(key=lambda item: str(item.get("label", "")))
    return items


def supervise_services(
    *,
    registry: ServiceRegistry | None = None,
    config_path: str | None = None,
    environment: str | None = None,
    run_root: str = DEFAULT_RUN_ROOT,
    run_group: str = DEFAULT_RUN_GROUP,
    interval_seconds: float = 5.0,
) -> None:
    interval = max(1.0, float(interval_seconds))
    logger.info("Starting service supervisor loop (interval=%.1fs)", interval)
    while True:
        result = reconcile_services(
            registry=registry,
            config_path=config_path,
            environment=environment,
            run_root=run_root,
            run_group=run_group,
        )
        if result["started"] or result["failed"]:
            logger.info("Service reconcile result: %s", result)
        time.sleep(interval)
