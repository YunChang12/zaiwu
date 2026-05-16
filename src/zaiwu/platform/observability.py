"""Observability helpers shared across Zaiwu services."""
from __future__ import annotations

import logging
from typing import Any

from zaiwu.platform.models import utc_now


class KeyValueFormatter(logging.Formatter):
    """Minimal structured formatter that stays readable in terminals."""

    def format(self, record: logging.LogRecord) -> str:
        base = f"{record.levelname} {record.name}: {record.getMessage()}"
        service_id = getattr(record, "service_id", None)
        owner = getattr(record, "owner", None)
        extras: list[str] = []
        if service_id:
            extras.append(f"service_id={service_id}")
        if owner:
            extras.append(f"owner={owner}")
        if extras:
            return f"{base} {' '.join(extras)}"
        return base


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(KeyValueFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


def build_health_report(
    service_id: str,
    owner: str,
    checks: list[dict[str, Any]],
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ok = all(bool(item.get("ok")) for item in checks)
    payload = {
        "ok": ok,
        "service_id": service_id,
        "owner": owner,
        "checks": checks,
        "timestamp": utc_now(),
    }
    if extras:
        payload.update(extras)
    return payload
