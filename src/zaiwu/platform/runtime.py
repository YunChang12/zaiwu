"""Runtime helpers for launching and supervising local services."""
from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from zaiwu.platform.models import utc_now

try:
    import fcntl
except ImportError:  # pragma: no cover - not expected on Unix-like dev hosts
    fcntl = None

logger = logging.getLogger(__name__)
_DETACHED_PROCESSES: list[subprocess.Popen[str]] = []


def _parse_optional_float(value: str) -> float | None:
    text = str(value).strip()
    if not text or text.upper() in {"N/A", "[N/A]", "NOT SUPPORTED", "[NOT SUPPORTED]"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _src_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _with_src_on_pythonpath(env: dict[str, str] | None = None) -> dict[str, str]:
    merged = dict(env or os.environ.copy())
    source_root = str(_src_root())
    current = merged.get("PYTHONPATH", "")
    parts = [part for part in current.split(os.pathsep) if part]
    if source_root not in parts:
        parts.insert(0, source_root)
    merged["PYTHONPATH"] = os.pathsep.join(parts)
    return merged


def _track_detached_process(proc: subprocess.Popen[str]) -> subprocess.Popen[str]:
    """Keep a reference to long-lived detached processes to avoid GC warnings."""
    alive: list[subprocess.Popen[str]] = []
    for item in _DETACHED_PROCESSES:
        if item.poll() is None:
            alive.append(item)
    alive.append(proc)
    _DETACHED_PROCESSES[:] = alive
    return proc


def find_free_port(start: int, search_window: int = 200) -> int:
    for port in range(start, start + search_window):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free TCP port found starting at {start}")


def wait_for_port(port: int, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.3)
    return False


def resolve_python(venv: str | None = None) -> str:
    if not venv:
        return sys.executable
    scripts_dir = "Scripts" if os.name == "nt" else "bin"
    return str(Path(venv).expanduser() / scripts_dir / "python")


def is_process_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def terminate_process(proc: subprocess.Popen[bytes] | subprocess.Popen[str], timeout: float = 5.0) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _read_pid(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        value = int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return None
    if not is_process_running(value):
        return None
    return value


def _write_pid(path: Path, pid: int) -> None:
    path.write_text(str(pid), encoding="utf-8")


def load_supervisor_state(run_dir: str, label: str) -> dict[str, Any] | None:
    base = Path(run_dir).expanduser()
    state_path = base / f"{label}.state.json"
    if not state_path.exists():
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    supervisor_pid = _read_pid(base / f"{label}.supervisor.pid")
    worker_pid = _read_pid(base / f"{label}.pid")
    data["label"] = label
    data["supervisor_pid"] = supervisor_pid or data.get("supervisor_pid")
    data["worker_pid"] = worker_pid or data.get("worker_pid")
    data["supervisor_alive"] = bool(supervisor_pid and is_process_running(supervisor_pid))
    data["worker_alive"] = bool(worker_pid and is_process_running(worker_pid))
    status = str(data.get("status", "unknown"))
    desired_state = str(data.get("desired_state", "stopped"))
    if not data["supervisor_alive"] and desired_state == "running":
        if data["worker_alive"]:
            status = "orphaned"
        elif status not in {"stopped", "failed"}:
            status = "stopped"
    data["status"] = status
    return data


def _kill_pid(pid: int, timeout: float = 5.0) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return False

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_process_running(pid):
            return True
        time.sleep(0.1)

    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        return False
    time.sleep(0.2)
    return not is_process_running(pid)


def _resolve_run_dir(run_root: str, run_group: str) -> Path:
    root = Path(run_root).expanduser()
    if run_group in {"", "."}:
        return root
    return root / run_group


def resolve_supervisor_state(run_root: str, run_group: str, label: str) -> dict[str, Any] | None:
    run_dir = _resolve_run_dir(run_root, run_group)
    state = load_supervisor_state(str(run_dir), label)
    if state is None:
        return None
    enriched = dict(state)
    enriched["run_dir"] = str(run_dir)
    enriched["run_group"] = run_group or "."
    return enriched


def list_supervisor_states(run_dir: str) -> list[dict[str, Any]]:
    base = Path(run_dir).expanduser()
    states: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.state.json")):
        label = path.name[:-len(".state.json")]
        state = load_supervisor_state(str(base), label)
        if state is not None:
            states.append(state)
    return states


def discover_supervisor_states(run_root: str) -> list[dict[str, Any]]:
    """Discover supervised worker state files under *run_root* recursively."""
    root = Path(run_root).expanduser()
    if not root.exists():
        return []

    items: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.state.json")):
        label = path.name[:-len(".state.json")]
        run_dir = path.parent
        state = load_supervisor_state(str(run_dir), label)
        if state is None:
            continue
        relative_dir = run_dir.relative_to(root)
        run_group = relative_dir.as_posix() if relative_dir.parts else "."
        enriched = dict(state)
        enriched["run_dir"] = str(run_dir)
        enriched["run_group"] = run_group
        items.append(enriched)

    items.sort(key=lambda item: (str(item.get("run_group", "")), str(item.get("label", ""))))
    return items


def read_worker_log(
    run_root: str,
    run_group: str,
    label: str,
    *,
    kind: str = "worker",
    max_bytes: int = 32768,
) -> dict[str, Any]:
    state = resolve_supervisor_state(run_root, run_group, label)
    if state is None:
        raise FileNotFoundError(f"Unknown supervised worker: {run_group}/{label}")

    log_path: Path | None = None
    if kind == "worker":
        value = state.get("log_path")
        if isinstance(value, str) and value:
            log_path = Path(value).expanduser()
    elif kind == "supervisor":
        log_dir = Path(str(state["run_dir"])) / "logs"
        log_path = log_dir / f"{label}.supervisor.log"
    else:
        raise ValueError(f"Unsupported log kind: {kind}")

    if log_path is None:
        raise FileNotFoundError(f"No log path configured for {run_group}/{label}")
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    data = log_path.read_bytes()
    tail = data[-max_bytes:] if len(data) > max_bytes else data
    text = tail.decode("utf-8", errors="replace")
    return {
        "label": label,
        "run_group": run_group or ".",
        "kind": kind,
        "log_path": str(log_path),
        "truncated": len(data) > len(tail),
        "content": text,
    }


def read_gpu_metrics(timeout: float = 2.0) -> dict[str, Any]:
    """Read current GPU utilization using nvidia-smi when available."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,memory.free,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=max(0.1, float(timeout)),
        )
    except FileNotFoundError:
        return {"available": False, "items": [], "error": "nvidia-smi not found"}
    except subprocess.TimeoutExpired:
        return {"available": False, "items": [], "error": "nvidia-smi timed out"}
    except Exception as exc:
        return {"available": False, "items": [], "error": str(exc)}

    if completed.returncode != 0:
        error_text = (completed.stderr or completed.stdout or "nvidia-smi failed").strip()
        return {"available": False, "items": [], "error": error_text}

    items: list[dict[str, Any]] = []
    for raw_line in completed.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 8:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue

        gpu_utilization = _parse_optional_float(parts[2])
        memory_bandwidth_utilization = _parse_optional_float(parts[3])
        memory_used_mb = _parse_optional_float(parts[4])
        memory_total_mb = _parse_optional_float(parts[5])
        memory_free_mb = _parse_optional_float(parts[6])
        temperature_c = _parse_optional_float(parts[7])
        memory_used_percent: float | None = None
        if memory_used_mb is not None and memory_total_mb not in {None, 0.0}:
            memory_used_percent = round((memory_used_mb / memory_total_mb) * 100.0, 1)

        items.append(
            {
                "index": index,
                "name": parts[1],
                "gpu_utilization": gpu_utilization,
                "memory_bandwidth_utilization": memory_bandwidth_utilization,
                "memory_utilization": memory_bandwidth_utilization,
                "memory_used_percent": memory_used_percent,
                "memory_used_mb": memory_used_mb,
                "memory_total_mb": memory_total_mb,
                "memory_free_mb": memory_free_mb,
                "memory_used_gb": round(memory_used_mb / 1024.0, 1) if memory_used_mb is not None else None,
                "memory_total_gb": round(memory_total_mb / 1024.0, 1) if memory_total_mb is not None else None,
                "memory_free_gb": round(memory_free_mb / 1024.0, 1) if memory_free_mb is not None else None,
                "temperature_c": temperature_c,
            }
        )

    return {
        "available": bool(items),
        "items": items,
        "error": None if items else "No GPU metrics returned",
    }


def stop_supervised_worker(
    run_root: str,
    run_group: str,
    label: str,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    state = resolve_supervisor_state(run_root, run_group, label)
    if state is None:
        raise FileNotFoundError(f"Unknown supervised worker: {run_group}/{label}")

    supervisor_pid = state.get("supervisor_pid")
    worker_pid = state.get("worker_pid")

    stopped_supervisor = False
    stopped_worker = False
    if isinstance(supervisor_pid, int) and is_process_running(supervisor_pid):
        stopped_supervisor = _kill_pid(supervisor_pid, timeout=timeout)
    if isinstance(worker_pid, int) and is_process_running(worker_pid):
        stopped_worker = _kill_pid(worker_pid, timeout=timeout)

    deadline = time.monotonic() + timeout
    refreshed = resolve_supervisor_state(run_root, run_group, label)
    while time.monotonic() < deadline:
        if refreshed is None or (
            not refreshed.get("supervisor_alive") and not refreshed.get("worker_alive")
        ):
            break
        time.sleep(0.1)
        refreshed = resolve_supervisor_state(run_root, run_group, label)

    return {
        "ok": True,
        "action": "stop",
        "label": label,
        "run_group": run_group or ".",
        "stopped_supervisor": stopped_supervisor,
        "stopped_worker": stopped_worker,
        "state": refreshed,
    }


def restart_supervised_worker(
    run_root: str,
    run_group: str,
    label: str,
    *,
    timeout: float = 8.0,
) -> dict[str, Any]:
    state = resolve_supervisor_state(run_root, run_group, label)
    if state is None:
        raise FileNotFoundError(f"Unknown supervised worker: {run_group}/{label}")

    stop_supervised_worker(run_root, run_group, label, timeout=max(2.0, timeout / 2))

    run_dir = Path(str(state["run_dir"]))
    log_path = state.get("log_path")
    if isinstance(log_path, str) and log_path:
        log_dir = Path(log_path).expanduser().parent
    else:
        log_dir = run_dir / "logs"

    module = str(state.get("module") or "")
    if not module:
        raise ValueError(f"Missing module in worker state: {run_group}/{label}")

    args = [str(item) for item in state.get("args", [])] if isinstance(state.get("args"), list) else []
    ready_port = state.get("ready_port")
    if not isinstance(ready_port, int):
        ready_port = None

    proc = launch_supervisor_process(
        label=label,
        module=module,
        args=args,
        run_dir=str(run_dir),
        log_dir=str(log_dir),
        venv=state.get("venv") if isinstance(state.get("venv"), str) else None,
        cwd=state.get("cwd") if isinstance(state.get("cwd"), str) else None,
        ready_port=ready_port,
        ready_timeout=float(state.get("ready_timeout_seconds", 120.0) or 120.0),
        restart_delay_min=float(state.get("restart_delay_min_seconds", 1.0) or 1.0),
        restart_delay_max=float(state.get("restart_delay_max_seconds", 30.0) or 30.0),
        poll_interval=float(state.get("poll_interval_seconds", 1.0) or 1.0),
        env=os.environ.copy(),
    )

    launched = wait_for_supervisor_start(str(run_dir), label, timeout=timeout)
    return {
        "ok": proc.poll() is None or (launched is not None and launched.get("supervisor_alive")),
        "action": "restart",
        "label": label,
        "run_group": run_group or ".",
        "state": launched,
    }


class BackgroundProcessLauncher:
    """Launch Python module services with detached stdio."""

    def __init__(self, log_dir: str) -> None:
        self.log_dir = Path(log_dir).expanduser()
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def launch(
        self,
        module: str,
        args: list[str],
        *,
        label: str,
        venv: str | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> subprocess.Popen[str]:
        python = resolve_python(venv)
        cmd = [python, "-m", module, *args]
        log_path = self.log_dir / f"{label}.log"
        logger.info("Launching %s -> %s", label, log_path)
        launch_env = _with_src_on_pythonpath(env)
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(f"\n--- Starting {label} at {time.ctime()} ---\n")
            log_file.write(f"Command: {' '.join(cmd)}\n")
            log_file.flush()
            return subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                start_new_session=True,
                env=launch_env,
                text=True,
            )


class _LeaseFile:
    """Best-effort single-owner lease used to prevent duplicate supervisors."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle: Any = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.path, "a+", encoding="utf-8")
        if fcntl is None:
            return True
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            self._handle.close()
            self._handle = None
            return False

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            try:
                self._handle.close()
            finally:
                self._handle = None
                self.path.unlink(missing_ok=True)


class ServiceSupervisor:
    """Keep a worker process alive and restart it on failure."""

    def __init__(
        self,
        *,
        label: str,
        module: str,
        args: list[str],
        run_dir: str,
        log_dir: str,
        venv: str | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        ready_port: int | None = None,
        ready_timeout: float = 120.0,
        restart_delay_min: float = 1.0,
        restart_delay_max: float = 30.0,
        poll_interval: float = 1.0,
    ) -> None:
        self.label = label
        self.module = module
        self.args = list(args)
        self.run_dir = Path(run_dir).expanduser()
        self.log_dir = Path(log_dir).expanduser()
        self.venv = venv
        self.cwd = cwd
        self.env = _with_src_on_pythonpath(env)
        self.ready_port = ready_port
        self.ready_timeout = ready_timeout
        self.restart_delay_min = restart_delay_min
        self.restart_delay_max = restart_delay_max
        self.poll_interval = poll_interval
        self._stop_requested = False
        self._lease = _LeaseFile(self.run_dir / f"{self.label}.lock")
        self._state: dict[str, Any] = {
            "label": self.label,
            "module": self.module,
            "args": list(self.args),
            "cwd": self.cwd,
            "venv": self.venv,
            "ready_timeout_seconds": self.ready_timeout,
            "restart_delay_min_seconds": self.restart_delay_min,
            "restart_delay_max_seconds": self.restart_delay_max,
            "poll_interval_seconds": self.poll_interval,
            "desired_state": "running",
            "status": "starting",
            "ready": False,
            "ready_port": self.ready_port,
            "launch_count": 0,
            "restart_count": 0,
            "last_exit_code": None,
            "last_exit_at": None,
            "last_error": None,
            "supervisor_pid": None,
            "worker_pid": None,
            "started_at": utc_now(),
            "heartbeat_at": utc_now(),
            "updated_at": utc_now(),
            "log_path": str(self.log_dir / f"{self.label}.log"),
        }

    @property
    def state_path(self) -> Path:
        return self.run_dir / f"{self.label}.state.json"

    @property
    def supervisor_pid_path(self) -> Path:
        return self.run_dir / f"{self.label}.supervisor.pid"

    @property
    def worker_pid_path(self) -> Path:
        return self.run_dir / f"{self.label}.pid"

    def _persist_state(self, **updates: Any) -> None:
        self._state.update(updates)
        self._state["updated_at"] = utc_now()
        self.state_path.write_text(
            json.dumps(self._state, ensure_ascii=True, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _install_signal_handlers(self) -> None:
        def _handle_signal(signum: int, _frame: Any) -> None:
            logger.info("Supervisor %s received signal %s; shutting down.", self.label, signum)
            self._stop_requested = True

        for signum in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(signum, _handle_signal)
            except ValueError:  # pragma: no cover - only if invoked off main thread
                continue

    def _launch_worker(self) -> subprocess.Popen[str]:
        launcher = BackgroundProcessLauncher(str(self.log_dir))
        proc = launcher.launch(
            module=self.module,
            args=self.args,
            label=self.label,
            venv=self.venv,
            cwd=self.cwd,
            env=self.env,
        )
        _write_pid(self.worker_pid_path, proc.pid)
        self._persist_state(
            status="starting",
            ready=False,
            worker_pid=proc.pid,
            launch_count=int(self._state.get("launch_count", 0)) + 1,
            last_error=None,
            heartbeat_at=utc_now(),
        )
        return proc

    def _wait_for_ready(self, proc: subprocess.Popen[str]) -> bool:
        if self.ready_port is None:
            return proc.poll() is None

        deadline = time.monotonic() + self.ready_timeout
        while time.monotonic() < deadline and not self._stop_requested:
            if proc.poll() is not None:
                return False
            if wait_for_port(self.ready_port, timeout=0.5):
                return True
        return False

    def _mark_backoff(self, proc: subprocess.Popen[str] | None, exit_code: int | None, delay_seconds: float) -> None:
        self.worker_pid_path.unlink(missing_ok=True)
        self._persist_state(
            status="backoff",
            ready=False,
            worker_pid=None,
            last_exit_code=exit_code,
            last_exit_at=utc_now(),
            last_error=f"worker exited with code {exit_code}",
            restart_count=int(self._state.get("restart_count", 0)) + 1,
            next_restart_delay_seconds=delay_seconds,
            heartbeat_at=utc_now(),
        )
        if proc is not None:
            logger.warning(
                "Worker %s exited with code %s; restarting in %.1fs.",
                self.label,
                exit_code,
                delay_seconds,
            )

    def _stop_worker(self, proc: subprocess.Popen[str] | None) -> None:
        if proc is None:
            self.worker_pid_path.unlink(missing_ok=True)
            return
        terminate_process(proc)
        self.worker_pid_path.unlink(missing_ok=True)

    def run_forever(self) -> int:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._install_signal_handlers()

        if not self._lease.acquire():
            logger.error("Worker %s is already supervised; refusing duplicate start.", self.label)
            return 2

        _write_pid(self.supervisor_pid_path, os.getpid())
        self._persist_state(supervisor_pid=os.getpid(), status="starting", heartbeat_at=utc_now())

        current_delay = self.restart_delay_min
        active_proc: subprocess.Popen[str] | None = None
        try:
            while not self._stop_requested:
                active_proc = self._launch_worker()
                if not self._wait_for_ready(active_proc):
                    if self._stop_requested:
                        break
                    exit_code = active_proc.poll()
                    if exit_code is None:
                        logger.warning(
                            "Worker %s did not become ready within %.1fs; recycling it.",
                            self.label,
                            self.ready_timeout,
                        )
                        self._stop_worker(active_proc)
                        exit_code = active_proc.poll()
                    self._mark_backoff(active_proc, exit_code, current_delay)
                    deadline = time.monotonic() + current_delay
                    while time.monotonic() < deadline and not self._stop_requested:
                        time.sleep(0.2)
                    current_delay = min(self.restart_delay_max, max(self.restart_delay_min, current_delay * 2))
                    continue

                current_delay = self.restart_delay_min
                self._persist_state(
                    status="running",
                    ready=True,
                    worker_pid=active_proc.pid,
                    heartbeat_at=utc_now(),
                    last_error=None,
                    next_restart_delay_seconds=current_delay,
                )
                while not self._stop_requested:
                    exit_code = active_proc.poll()
                    if exit_code is not None:
                        self._mark_backoff(active_proc, exit_code, current_delay)
                        deadline = time.monotonic() + current_delay
                        while time.monotonic() < deadline and not self._stop_requested:
                            time.sleep(0.2)
                        current_delay = min(
                            self.restart_delay_max,
                            max(self.restart_delay_min, current_delay * 2),
                        )
                        break
                    self._persist_state(status="running", ready=True, heartbeat_at=utc_now())
                    time.sleep(self.poll_interval)

            self._persist_state(status="stopping", desired_state="stopped", ready=False, heartbeat_at=utc_now())
            self._stop_worker(active_proc)
            self._persist_state(
                status="stopped",
                desired_state="stopped",
                ready=False,
                worker_pid=None,
                supervisor_pid=None,
                heartbeat_at=utc_now(),
            )
            return 0
        finally:
            self.worker_pid_path.unlink(missing_ok=True)
            self.supervisor_pid_path.unlink(missing_ok=True)
            self._lease.release()


def launch_supervisor_process(
    *,
    label: str,
    module: str,
    args: list[str],
    run_dir: str,
    log_dir: str,
    venv: str | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    ready_port: int | None = None,
    ready_timeout: float = 120.0,
    restart_delay_min: float = 1.0,
    restart_delay_max: float = 30.0,
    poll_interval: float = 1.0,
) -> subprocess.Popen[str]:
    launcher = BackgroundProcessLauncher(log_dir)
    supervisor_args = [
        "--label",
        label,
        "--module",
        module,
        "--run-dir",
        run_dir,
        "--log-dir",
        log_dir,
        "--ready-timeout",
        str(ready_timeout),
        "--restart-delay-min",
        str(restart_delay_min),
        "--restart-delay-max",
        str(restart_delay_max),
        "--poll-interval",
        str(poll_interval),
    ]
    if venv:
        supervisor_args.extend(["--venv", venv])
    if cwd:
        supervisor_args.extend(["--cwd", cwd])
    if ready_port is not None:
        supervisor_args.extend(["--ready-port", str(ready_port)])
    for item in args:
        supervisor_args.append(f"--child-arg={item}")
    proc = launcher.launch(
        module="zaiwu.ops.worker_supervisor",
        args=supervisor_args,
        label=f"{label}.supervisor",
        cwd=cwd,
        env=env,
    )
    return _track_detached_process(proc)


def wait_for_supervisor_start(run_dir: str, label: str, timeout: float = 5.0) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = load_supervisor_state(run_dir, label)
        if state is not None and state.get("supervisor_alive"):
            return state
        time.sleep(0.2)
    return load_supervisor_state(run_dir, label)
