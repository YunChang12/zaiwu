#!/usr/bin/env python3
"""
MCP Manager

Manages the lifecycle of MCP services in the local directory.
Supports background tracking, starting, stopping, and restarting.

Usage
-----
    python -m zaiwu.transports.mcp.mcp_manager start <service|all> [args...]
    python -m zaiwu.transports.mcp.mcp_manager stop <service|all>
    python -m zaiwu.transports.mcp.mcp_manager restart <service|all> [args...]
    python -m zaiwu.transports.mcp.mcp_manager status
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from zaiwu.platform.config import DEFAULT_CONFIG_PATH, DEFAULT_SERVICE_DOMAIN
from zaiwu.platform.runtime import (
    is_process_running,
    launch_supervisor_process,
    load_supervisor_state,
    wait_for_supervisor_start,
)
from zaiwu.platform.registry import build_default_registry
from zaiwu.platform.service_manager import start_registered_service

logger = logging.getLogger("mcp_manager")

ZAIWU_DIR = Path(__file__).resolve().parents[2]
SERVICES_DIR = ZAIWU_DIR / "services"
PROJECT_ROOT = Path(__file__).resolve().parents[4]
RUNS_DIR = Path("/tmp/zaiwu/runs/services").expanduser()
LOGS_DIR = RUNS_DIR / "logs"


def setup_dirs() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def get_available_services() -> list[str]:
    """Resolve launchable MCP services from the shared service registry."""
    try:
        registry = build_default_registry()
        services = {
            descriptor.service_id.split(".", 1)[1]
            for descriptor in registry.iter_launchable_services(domain=DEFAULT_SERVICE_DOMAIN)
        }
        services.add("unified")
        return sorted(services)
    except Exception:
        services = []
        for d in SERVICES_DIR.iterdir():
            if d.is_dir() and not d.name.startswith("_") and (d / "server.py").exists():
                services.append(d.name)
        services.append("unified")
        return sorted(services)


def _resolve_service_module(service: str) -> str:
    if service == "unified":
        return "zaiwu.transports.mcp.unified.server"
    descriptor = build_default_registry().get_service(f"{DEFAULT_SERVICE_DOMAIN}.{service}")
    if descriptor is not None and descriptor.runtime is not None:
        return descriptor.runtime.module
    return f"zaiwu.services.{service}.server"


def _process_patterns(service: str) -> list[str]:
    if service == "unified":
        return ["zaiwu.transports.mcp.unified.server"]
    return [f"zaiwu.services.{service}.server"]


def _get_pid_file(service: str) -> Path:
    return RUNS_DIR / f"{service}.pid"


def _get_supervisor_pid_file(service: str) -> Path:
    return RUNS_DIR / f"{service}.supervisor.pid"


def _get_args_file(service: str) -> Path:
    return RUNS_DIR / f"{service}.args"


def _get_log_file(service: str) -> Path:
    return LOGS_DIR / f"{service}.log"


def _extract_port_from_args(args_list: list[str]) -> str:
    """Best-effort parse of --port from CLI args."""
    for idx, token in enumerate(args_list):
        if token == "--port":
            if idx + 1 < len(args_list):
                return str(args_list[idx + 1])
            return "?"
        if token.startswith("--port="):
            _, value = token.split("=", 1)
            return value or "?"
    return "stdio"


def _get_service_port(service: str) -> str:
    args_file = _get_args_file(service)
    if not args_file.exists():
        return "-"
    try:
        args_list = json.loads(args_file.read_text())
        if isinstance(args_list, list):
            return _extract_port_from_args([str(x) for x in args_list])
    except Exception:
        return "?"
    return "?"


def is_running(pid: int) -> bool:
    """Check if a process with a given PID is currently running."""
    return is_process_running(pid)


def get_service_state(service: str) -> dict[str, object] | None:
    return load_supervisor_state(str(RUNS_DIR), service)


def get_supervisor_pid(service: str) -> int | None:
    state = get_service_state(service)
    if state is not None and state.get("supervisor_alive"):
        value = state.get("supervisor_pid")
        return int(value) if isinstance(value, int) else None

    path = _get_supervisor_pid_file(service)
    if not path.exists():
        return None
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return None
    return pid if is_running(pid) else None


def get_service_pid(service: str) -> int | None:
    """Return the running PID of a service, or None if stopped."""
    state = get_service_state(service)
    if state is not None and state.get("worker_alive"):
        value = state.get("worker_pid")
        return int(value) if isinstance(value, int) else None

    pid_file = _get_pid_file(service)
    if not pid_file.exists():
        return None
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        if is_running(pid):
            return pid
        else:
            pid_file.unlink()  # Cleanup stale pid file
            return None
    except Exception:
        return None


def start_service(service: str, args_list: list[str]) -> bool:
    """Start a service in the background."""
    if service not in get_available_services():
        logger.error(f"Unknown service: {service}")
        return False

    if service != "unified" and not args_list:
        try:
            result = start_registered_service(
                f"{DEFAULT_SERVICE_DOMAIN}.{service}",
                registry=build_default_registry(),
                config_path=DEFAULT_CONFIG_PATH,
                run_root="/tmp/zaiwu/runs",
                run_group="services",
            )
        except Exception as exc:
            logger.error("Failed to start %s from registry/config: %s", service, exc)
            return False
        logger.info("Start result for %s: %s", service, result.get("status"))
        return bool(result.get("ok"))

    module = _resolve_service_module(service)
    if "-h" in args_list or "--help" in args_list:
        cmd = [sys.executable, "-m", module] + args_list
        subprocess.run(cmd)
        return True

    state = get_service_state(service)
    supervisor_pid = get_supervisor_pid(service)
    worker_pid = get_service_pid(service)
    if supervisor_pid:
        logger.info(
            "Service %s is already supervised (supervisor=%s worker=%s status=%s). Use restart.",
            service,
            supervisor_pid,
            worker_pid or "-",
            state.get("status") if state else "unknown",
        )
        return True
    if worker_pid:
        logger.warning(
            "Service %s already has an unmanaged worker process (PID: %s). Refusing duplicate start; use restart.",
            service,
            worker_pid,
        )
        return False

    setup_dirs()
    # Save the arguments so we can reuse them on restart
    _get_args_file(service).write_text(json.dumps(args_list), encoding="utf-8")

    log_file = _get_log_file(service)
    port_hint = _extract_port_from_args(args_list)
    ready_port = int(port_hint) if port_hint.isdigit() else None

    logger.info("Starting supervised worker %s -> %s", service, log_file)
    proc = launch_supervisor_process(
        label=service,
        module=module,
        args=args_list,
        run_dir=str(RUNS_DIR),
        log_dir=str(LOGS_DIR),
        ready_port=ready_port,
        env=os.environ.copy(),
        cwd=str(PROJECT_ROOT),
    )

    launched_state = wait_for_supervisor_start(str(RUNS_DIR), service, timeout=5.0)
    if launched_state is not None and launched_state.get("supervisor_alive"):
        logger.info(
            "Started %s with supervisor PID %s and worker PID %s.",
            service,
            launched_state.get("supervisor_pid"),
            launched_state.get("worker_pid") or "-",
        )
        return True

    exit_code = proc.poll()
    if exit_code is not None:
        logger.error("Supervisor for %s exited early with code %s.", service, exit_code)
        return False

    logger.warning("Supervisor for %s is still starting; monitor with status.", service)
    return True


def _kill_pid(pid: int, label: str) -> bool:
    """Send SIGTERM, wait, then SIGKILL if needed. Return True on success."""
    logger.info(f"Stopping {label} (PID: {pid})...")
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(50):
            if not is_running(pid):
                return True
            time.sleep(0.1)
        if is_running(pid):
            logger.warning(f"{label} did not stop cleanly, sending SIGKILL...")
            os.kill(pid, signal.SIGKILL)
            time.sleep(0.5)
        return True
    except OSError as e:
        logger.error(f"Failed to stop {label}: {e}")
        return False


def _find_pids_by_pattern(pattern: str) -> list[int]:
    """Find PIDs of processes whose command line matches *pattern* (via ps + grep)."""
    try:
        out = subprocess.check_output(
            ["ps", "aux"], text=True, stderr=subprocess.DEVNULL,
        )
        my_pid = os.getpid()
        pids: list[int] = []
        for line in out.splitlines():
            if pattern in line and "grep" not in line:
                parts = line.split()
                if len(parts) >= 2:
                    pid = int(parts[1])
                    if pid != my_pid:
                        pids.append(pid)
        return pids
    except Exception:
        return []


def stop_service(service: str) -> bool:
    """Gracefully stop a service.

    Checks the PID file first.  If no PID file exists (e.g. the process was
    started outside mcp_manager), falls back to ``ps`` grep for processes
    matching the service runtime module.

    For the *unified* service the fallback also catches its child sub-services
    (``zaiwu.services.*.server``) so that ``stop unified`` or ``stop all``
    reliably cleans up everything.
    """
    supervisor_pid = get_supervisor_pid(service)
    worker_pid = get_service_pid(service)
    if supervisor_pid:
        _kill_pid(supervisor_pid, f"{service}-supervisor")
        for path in (_get_supervisor_pid_file(service), _get_pid_file(service)):
            if path.exists():
                path.unlink()
        if worker_pid and is_running(worker_pid):
            _kill_pid(worker_pid, f"{service}-worker")
        logger.info("Stopped %s.", service)
        if service == "unified":
            _stop_orphan_subservices()
        return True

    if worker_pid:
        _kill_pid(worker_pid, f"{service}-worker")
        pid_file = _get_pid_file(service)
        if pid_file.exists():
            pid_file.unlink()
        logger.info("Stopped unmanaged worker %s.", service)
        if service == "unified":
            _stop_orphan_subservices()
        return True

    # Fallback: search for the process via ps
    pids: list[int] = []
    for pattern in _process_patterns(service):
        pids.extend(_find_pids_by_pattern(pattern))
    pids = sorted(set(pids))
    if not pids:
        logger.info(f"Service {service} is not running.")
        return True

    for p in pids:
        _kill_pid(p, f"{service}(pid={p})")
    logger.info(f"Stopped {service} (found via ps, {len(pids)} process(es)).")

    # For unified, also clean up child sub-services.
    if service == "unified":
        _stop_orphan_subservices()

    return True


def _stop_orphan_subservices() -> None:
    """Kill any leftover service worker processes spawned below unified."""
    pids = _find_pids_by_pattern("zaiwu.services.")
    if pids:
        logger.info(f"Cleaning up {len(pids)} remaining sub-service process(es)...")
        for p in pids:
            _kill_pid(p, f"sub-service(pid={p})")


def status_services() -> None:
    """Print the current running status of all auto-discovered services.

    Checks PID files first, then falls back to ``ps`` grep so that services
    started outside mcp_manager are still visible.
    """
    services = get_available_services()
    print(f"\n{'Service Name':<25} {'Status':<12} {'Supervisor':<11} {'Worker':<8} {'Restarts':<9} {'Port':<8}")
    print("-" * 82)
    for s in services:
        state = get_service_state(s)
        supervisor_pid = get_supervisor_pid(s)
        worker_pid = get_service_pid(s)
        port = _get_service_port(s)
        if state and supervisor_pid:
            status = str(state.get("status", "unknown")).upper()
            restarts = str(state.get("restart_count", 0))
            print(
                f"{s:<25} {status:<12} {supervisor_pid:<11} {str(worker_pid or '-'):<8} {restarts:<9} {port:<8}"
            )
            continue
        if state and worker_pid:
            restarts = str(state.get("restart_count", 0))
            print(f"{s:<25} {'ORPHANED':<12} {'-':<11} {worker_pid:<8} {restarts:<9} {port:<8}")
            continue

        if not worker_pid:
            # Fallback: look for the process via ps
            fallback_pids: list[int] = []
            for pattern in _process_patterns(s):
                fallback_pids.extend(_find_pids_by_pattern(pattern))
            worker_pid = sorted(set(fallback_pids))[0] if fallback_pids else None
        if worker_pid:
            print(f"{s:<25} {'UNMANAGED':<12} {'-':<11} {worker_pid:<8} {'-':<9} {port:<8}")
        else:
            print(f"{s:<25} {'STOPPED':<12} {'-':<11} {'-':<8} {'-':<9} {port:<8}")
    print()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    if len(sys.argv) < 2:
        print("Usage: python -m zaiwu.transports.mcp.mcp_manager <start|stop|restart|status> <service_name|all> [args...]")
        sys.exit(1)

    command = sys.argv[1].lower()

    if command == "status":
        status_services()
        return

    if len(sys.argv) < 3:
        print(f"Usage: python -m zaiwu.transports.mcp.mcp_manager {command} <service_name|all> [args...]")
        sys.exit(1)

    target = sys.argv[2]
    extra_args = sys.argv[3:]

    services = get_available_services()
    if target == "all":
        targets = services
    else:
        if target not in services:
            logger.error(f"Unknown service '{target}'. Discovered services: {', '.join(services)}")
            sys.exit(1)
        targets = [target]

    if command == "start":
        for s in targets:
            start_service(s, extra_args)

    elif command == "stop":
        for s in targets:
            stop_service(s)
        # After stopping all known services, clean up any remaining processes
        if target == "all":
            _stop_orphan_subservices()

    elif command == "restart":
        for s in targets:
            stop_service(s)

            # If no extra_args provided on restart, attempt to reuse previous args
            args_to_use = extra_args
            if not args_to_use:
                args_file = _get_args_file(s)
                if args_file.exists():
                    try:
                        args_to_use = json.loads(args_file.read_text())
                    except Exception:
                        pass

            start_service(s, args_to_use)

    else:
        logger.error(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
