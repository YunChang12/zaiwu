"""Reusable queued worker runtime for MCP services."""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.platform.models import ExecutionContext, JobRecord, JobSpec

logger = logging.getLogger(__name__)

OperationHandler = Callable[..., Any]
StatusProvider = Callable[[], dict[str, Any]]


class QueuedServiceRuntime:
    """Run service operations through the shared persisted job queue."""

    def __init__(
        self,
        *,
        service_id: str,
        jobs: JobManager,
        operations: dict[str, OperationHandler],
        job_poll_interval: float = 1.0,
        job_lease_seconds: float = 30.0,
        status_provider: StatusProvider | None = None,
        requested_target: str = "local",
        worker_name: str | None = None,
    ) -> None:
        self.service_id = service_id
        self.jobs = jobs
        self.operations = dict(operations)
        self.job_poll_interval = float(job_poll_interval)
        self.job_lease_seconds = float(job_lease_seconds)
        self.job_heartbeat_seconds = max(1.0, min(5.0, self.job_lease_seconds / 3.0))
        self.status_provider = status_provider
        self.execution_context = ExecutionContext(
            target=requested_target,
            labels={"service_id": service_id},
        )
        self.worker_id = f"{service_id}:{worker_name or threading.current_thread().name}:{threading.get_native_id()}"
        self._worker_thread: threading.Thread | None = None
        self._worker_stop = threading.Event()
        self._start_background_worker()

    def _handler_name(self, operation: str) -> str:
        return f"{self.service_id}.{operation}"

    def enqueue_operation(
        self,
        operation: str,
        payload: dict[str, Any] | None = None,
        *,
        requested_by: str = "mcp",
        labels: dict[str, str] | None = None,
    ) -> JobRecord:
        if operation not in self.operations:
            raise ValueError(f"Unsupported queued operation: {operation}")
        merged_labels = {"service_id": self.service_id}
        if labels:
            merged_labels.update({str(key): str(value) for key, value in labels.items()})
        return self.jobs.submit(
            JobSpec(
                handler=self._handler_name(operation),
                payload=payload or {},
                requested_by=requested_by,
                labels=merged_labels,
            ),
            execution_context=self.execution_context,
            enqueue_only=True,
        )

    def get_job_status(self, job_id: str) -> dict[str, Any]:
        record = self.jobs.get_job(job_id)
        if record is None:
            raise ValueError(f"Unknown job: {job_id}")
        return record.to_dict()

    def handled_job_names(self) -> list[str]:
        return [self._handler_name(name) for name in self.operations]

    def worker_status(self) -> dict[str, Any]:
        queue_counts = {"queued": 0, "running": 0, "cancel_requested": 0}
        handled = set(self.handled_job_names())
        for record in self.jobs.list_jobs():
            if record.spec.handler not in handled:
                continue
            if record.status in queue_counts:
                queue_counts[record.status] += 1
        payload = {
            "worker_id": self.worker_id,
            "worker_active": bool(self._worker_thread and self._worker_thread.is_alive()),
            "job_poll_interval": self.job_poll_interval,
            "job_lease_seconds": self.job_lease_seconds,
            "job_handlers": sorted(handled),
            "queue": queue_counts,
        }
        if self.status_provider is not None:
            try:
                payload.update(self.status_provider())
            except Exception:
                logger.exception("Failed to collect queue runtime status for %s", self.service_id)
        return payload

    def stop(self) -> None:
        self._worker_stop.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=1.0)

    def _start_background_worker(self) -> None:
        if self._worker_thread is not None:
            return
        label = self.service_id.rsplit(".", 1)[-1]
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name=f"{label}-queued-worker",
        )
        self._worker_thread.start()

    def _worker_loop(self) -> None:
        handlers = self.handled_job_names()
        logger.info(
            "%s queued worker started (poll_interval=%.2fs lease=%.1fs handlers=%s).",
            self.service_id,
            self.job_poll_interval,
            self.job_lease_seconds,
            handlers,
        )
        while not self._worker_stop.is_set():
            record = self.jobs.claim_next(
                handlers,
                worker_id=self.worker_id,
                execution_context=self.execution_context,
                lease_seconds=self.job_lease_seconds,
            )
            if record is None:
                self._worker_stop.wait(self.job_poll_interval)
                continue
            self._run_claimed_job(record)

    def _run_claimed_job(self, record: JobRecord) -> None:
        stop_heartbeat = threading.Event()

        def _heartbeat() -> None:
            while not stop_heartbeat.wait(self.job_heartbeat_seconds):
                updated = self.jobs.heartbeat(
                    record.spec.job_id,
                    worker_id=self.worker_id,
                    lease_seconds=self.job_lease_seconds,
                )
                if updated is None:
                    return

        heartbeat_thread = threading.Thread(
            target=_heartbeat,
            daemon=True,
            name=f"{self.service_id.rsplit('.', 1)[-1]}-job-heartbeat-{record.spec.job_id[:8]}",
        )
        heartbeat_thread.start()
        try:
            operation = record.spec.handler.rsplit(".", 1)[-1]
            handler = self.operations.get(operation)
            if handler is None:
                raise ValueError(f"Unsupported queued handler: {record.spec.handler}")
            result = handler(**record.spec.payload)
            self.jobs.complete_job(record.spec.job_id, result=result, worker_id=self.worker_id)
        except Exception as exc:
            logger.exception("%s queued worker failed job %s", self.service_id, record.spec.job_id)
            self.jobs.complete_job(record.spec.job_id, error=str(exc), worker_id=self.worker_id)
        finally:
            stop_heartbeat.set()
            heartbeat_thread.join(timeout=1.0)
