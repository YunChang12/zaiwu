"""Persistent job manager supporting both local execution and external workers."""
from __future__ import annotations

import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from zaiwu.platform.models import ExecutionContext, JobRecord, JobSpec, utc_now

try:
    import fcntl
except ImportError:  # pragma: no cover - not expected on Unix-like dev hosts
    fcntl = None

JobHandler = Callable[[JobSpec, ExecutionContext], Any]


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _utc_after(seconds: float) -> str:
    target = datetime.now(timezone.utc) + timedelta(seconds=seconds)
    return target.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _job_record_from_dict(data: dict[str, Any]) -> JobRecord:
    spec_data = data["spec"]
    spec = JobSpec(
        handler=spec_data["handler"],
        payload=spec_data.get("payload", {}),
        run_spec=None,
        requested_by=spec_data.get("requested_by", "system"),
        labels=spec_data.get("labels", {}),
        job_id=spec_data["job_id"],
        submitted_at=spec_data.get("submitted_at", utc_now()),
    )
    execution_context_data = data.get("execution_context")
    execution_context = None
    if isinstance(execution_context_data, dict):
        execution_context = ExecutionContext(**execution_context_data)
    return JobRecord(
        spec=spec,
        status=data["status"],
        execution_context=execution_context,
        result=data.get("result"),
        error=data.get("error"),
        assigned_to=data.get("assigned_to"),
        attempt_count=int(data.get("attempt_count", 0) or 0),
        heartbeat_at=data.get("heartbeat_at"),
        lease_expires_at=data.get("lease_expires_at"),
        started_at=data.get("started_at"),
        finished_at=data.get("finished_at"),
        updated_at=data.get("updated_at", utc_now()),
    )


class _PathLock:
    """Simple advisory file lock used to coordinate multiple processes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle: Any = None

    def __enter__(self) -> "_PathLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.path, "a+", encoding="utf-8")
        if fcntl is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._handle is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None


class JobManager:
    """File-backed queue with optional local in-process execution."""

    def __init__(self, state_dir: str = "/tmp/zaiwu/jobs", max_workers: int = 4) -> None:
        self.state_dir = Path(state_dir).expanduser()
        self.lock_dir = self.state_dir / ".locks"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._records: dict[str, JobRecord] = {}
        self._futures: dict[str, Future[Any]] = {}
        self._handlers: dict[str, JobHandler] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="zaiwu-job")
        self.refresh()

    def _record_path(self, job_id: str) -> Path:
        return self.state_dir / f"{job_id}.json"

    def _lock_path(self, job_id: str) -> Path:
        return self.lock_dir / f"{job_id}.lock"

    def _record_lock(self, job_id: str) -> _PathLock:
        return _PathLock(self._lock_path(job_id))

    def _load_record_from_path(self, path: Path) -> JobRecord | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        try:
            return _job_record_from_dict(data)
        except Exception:
            return None

    def _refresh_record(self, job_id: str) -> JobRecord | None:
        path = self._record_path(job_id)
        if not path.exists():
            self._records.pop(job_id, None)
            return None
        record = self._load_record_from_path(path)
        if record is not None:
            self._records[job_id] = record
        return record

    def refresh(self) -> None:
        records: dict[str, JobRecord] = {}
        for path in sorted(self.state_dir.glob("*.json")):
            record = self._load_record_from_path(path)
            if record is not None:
                records[record.spec.job_id] = record
        self._records = records

    def _persist_locked(self, record: JobRecord) -> None:
        path = self._record_path(record.spec.job_id)
        tmp_path = path.with_suffix(f"{path.suffix}.tmp")
        tmp_path.write_text(
            json.dumps(record.to_dict(), ensure_ascii=True, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tmp_path.replace(path)
        self._records[record.spec.job_id] = record

    def _is_lease_expired(self, record: JobRecord) -> bool:
        expires_at = _parse_utc(record.lease_expires_at)
        if expires_at is None:
            return True
        return expires_at <= datetime.now(timezone.utc)

    def register_handler(self, name: str, handler: JobHandler) -> None:
        self._handlers[name] = handler

    def available_handlers(self) -> list[str]:
        return sorted(self._handlers.keys())

    def enqueue(
        self,
        spec: JobSpec,
        *,
        execution_context: ExecutionContext | None = None,
    ) -> JobRecord:
        record = JobRecord(spec=spec, status="queued", execution_context=execution_context)
        with self._lock, self._record_lock(spec.job_id):
            self._persist_locked(record)
        return record

    def submit(
        self,
        spec: JobSpec,
        *,
        execution_context: ExecutionContext | None = None,
        enqueue_only: bool = False,
    ) -> JobRecord:
        if enqueue_only:
            return self.enqueue(spec, execution_context=execution_context)
        if spec.handler not in self._handlers:
            raise KeyError(f"Unknown job handler: {spec.handler}")
        ctx = execution_context or ExecutionContext()
        record = self.enqueue(spec, execution_context=ctx)
        with self._lock:
            future = self._executor.submit(self._run_job, spec.job_id, ctx)
            self._futures[spec.job_id] = future
        return record

    def _run_job(self, job_id: str, execution_context: ExecutionContext) -> None:
        worker_id = f"local:{threading.current_thread().name}"
        with self._lock, self._record_lock(job_id):
            record = self._refresh_record(job_id)
            if record is None:
                return
            if record.status == "cancel_requested":
                now = utc_now()
                record.status = "cancelled"
                record.finished_at = now
                record.updated_at = now
                self._persist_locked(record)
                return
            now = utc_now()
            record.status = "running"
            record.execution_context = execution_context
            record.assigned_to = worker_id
            record.attempt_count += 1
            record.started_at = record.started_at or now
            record.heartbeat_at = now
            record.updated_at = now
            self._persist_locked(record)

        try:
            handler = self._handlers[record.spec.handler]
            result = handler(record.spec, execution_context)
            self.complete_job(job_id, result=result, worker_id=worker_id)
        except Exception as exc:
            self.complete_job(job_id, error=str(exc), worker_id=worker_id)

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._refresh_record(job_id)

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            self.refresh()
            return [
                self._records[key]
                for key in sorted(
                    self._records.keys(),
                    key=lambda item: (
                        self._records[item].spec.submitted_at,
                        self._records[item].spec.job_id,
                    ),
                )
            ]

    def cancel_job(self, job_id: str) -> bool:
        with self._lock, self._record_lock(job_id):
            record = self._refresh_record(job_id)
            if record is None:
                return False
            if record.status in {"succeeded", "failed", "cancelled"}:
                return False
            now = utc_now()
            if record.status == "queued":
                record.status = "cancelled"
                record.finished_at = now
            else:
                record.status = "cancel_requested"
            record.updated_at = now
            self._persist_locked(record)
            future = self._futures.get(job_id)
            if future is not None:
                future.cancel()
            return True

    def claim_next(
        self,
        handler_names: list[str],
        *,
        worker_id: str,
        execution_context: ExecutionContext | None = None,
        lease_seconds: float = 30.0,
    ) -> JobRecord | None:
        allowed = set(handler_names)
        paths = sorted(
            self.state_dir.glob("*.json"),
            key=lambda path: (path.stat().st_mtime, path.name),
        )
        for path in paths:
            job_id = path.stem
            with self._lock, self._record_lock(job_id):
                record = self._refresh_record(job_id)
                if record is None or record.spec.handler not in allowed:
                    continue
                if record.status == "cancel_requested" and self._is_lease_expired(record):
                    now = utc_now()
                    record.status = "cancelled"
                    record.finished_at = now
                    record.updated_at = now
                    record.assigned_to = None
                    record.lease_expires_at = None
                    record.heartbeat_at = None
                    self._persist_locked(record)
                    continue
                if record.status == "queued":
                    pass
                elif record.status == "running" and self._is_lease_expired(record):
                    pass
                else:
                    continue
                now = utc_now()
                record.status = "running"
                record.execution_context = execution_context or record.execution_context
                record.assigned_to = worker_id
                record.attempt_count += 1
                record.started_at = record.started_at or now
                record.heartbeat_at = now
                record.lease_expires_at = _utc_after(lease_seconds)
                record.updated_at = now
                self._persist_locked(record)
                return record
        return None

    def heartbeat(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_seconds: float = 30.0,
    ) -> JobRecord | None:
        with self._lock, self._record_lock(job_id):
            record = self._refresh_record(job_id)
            if record is None:
                return None
            if record.assigned_to not in {None, worker_id}:
                return None
            if record.status not in {"running", "cancel_requested"}:
                return None
            now = utc_now()
            record.assigned_to = worker_id
            record.heartbeat_at = now
            record.lease_expires_at = _utc_after(lease_seconds)
            record.updated_at = now
            self._persist_locked(record)
            return record

    def complete_job(
        self,
        job_id: str,
        *,
        result: Any = None,
        error: str | None = None,
        worker_id: str | None = None,
    ) -> JobRecord | None:
        with self._lock, self._record_lock(job_id):
            record = self._refresh_record(job_id)
            if record is None:
                return None
            if worker_id is not None and record.assigned_to not in {None, worker_id}:
                return None
            now = utc_now()
            if record.status == "cancel_requested":
                record.status = "cancelled"
                record.error = None
            elif error is not None:
                record.status = "failed"
                record.error = str(error)
            else:
                record.status = "succeeded"
                record.result = result
                record.error = None
            record.assigned_to = worker_id or record.assigned_to
            record.finished_at = now
            record.updated_at = now
            record.heartbeat_at = now
            record.lease_expires_at = None
            self._persist_locked(record)
            return record
