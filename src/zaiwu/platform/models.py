"""Platform-facing data models shared across Zaiwu subsystems."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


def utc_now() -> str:
    """Return an ISO8601 UTC timestamp."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _serialize(value: Any) -> Any:
    if is_dataclass(value):
        return {k: _serialize(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _serialize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialize(v) for v in value]
    if isinstance(value, tuple):
        return [_serialize(v) for v in value]
    return value


@dataclass(slots=True)
class SerializableDataclass:
    """Mixin for compact JSON-ready representations."""

    def to_dict(self) -> dict[str, Any]:
        return _serialize(self)


@dataclass(slots=True)
class ResourceProfile(SerializableDataclass):
    cpu: str = "1"
    memory: str = "1Gi"
    gpu: str | None = None
    accelerator: str | None = None
    execution_targets: list[str] = field(default_factory=lambda: ["local"])


@dataclass(slots=True)
class ConfigFieldSpec(SerializableDataclass):
    name: str
    description: str
    required: bool = False
    default: Any = None


@dataclass(slots=True)
class HealthCheckSpec(SerializableDataclass):
    name: str
    kind: str
    target: str | None = None
    interval_seconds: int = 30


@dataclass(slots=True)
class ArtifactCapability(SerializableDataclass):
    input_modes: list[str] = field(default_factory=list)
    output_modes: list[str] = field(default_factory=list)
    reference_kinds: list[str] = field(default_factory=lambda: ["artifact_ref"])
    default_ttl_hours: float = 24.0


@dataclass(slots=True)
class JobCapability(SerializableDataclass):
    name: str
    async_supported: bool = False
    result_kind: str = "json"
    notes: str = ""


@dataclass(slots=True)
class ServiceEndpoint(SerializableDataclass):
    name: str
    protocol: str
    target: str
    audience: str = "internal"


@dataclass(slots=True)
class ModelRef(SerializableDataclass):
    model_id: str
    runtime: str
    provider: str
    location: str
    capabilities: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ArtifactRef(SerializableDataclass):
    artifact_id: str
    name: str
    kind: str
    path: str
    owner: str
    created_at: str = field(default_factory=utc_now)
    size: int | None = None
    content_type: str | None = None
    labels: dict[str, str] = field(default_factory=dict)
    ttl_hours: float | None = None


@dataclass(slots=True)
class ExecutionContext(SerializableDataclass):
    environment: str = "default"
    target: str = "local"
    host: str | None = None
    labels: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class RunSpec(SerializableDataclass):
    service_id: str
    operation: str
    params: dict[str, Any] = field(default_factory=dict)
    input_artifacts: list[str] = field(default_factory=list)
    execution_context: ExecutionContext = field(default_factory=ExecutionContext)


@dataclass(slots=True)
class JobSpec(SerializableDataclass):
    handler: str
    payload: dict[str, Any] = field(default_factory=dict)
    run_spec: RunSpec | None = None
    requested_by: str = "system"
    labels: dict[str, str] = field(default_factory=dict)
    job_id: str = field(default_factory=lambda: f"job-{uuid4().hex}")
    submitted_at: str = field(default_factory=utc_now)


@dataclass(slots=True)
class JobRecord(SerializableDataclass):
    spec: JobSpec
    status: str
    execution_context: ExecutionContext | None = None
    result: Any = None
    error: str | None = None
    assigned_to: str | None = None
    attempt_count: int = 0
    heartbeat_at: str | None = None
    lease_expires_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    updated_at: str = field(default_factory=utc_now)


@dataclass(slots=True)
class ServiceRuntimeSpec(SerializableDataclass):
    module: str
    required_config_key: str | None = None
    dependency_url_args: dict[str, str] = field(default_factory=dict)
    tool_rename: dict[str, str] = field(default_factory=dict)
    default_internal_port: int | None = None


@dataclass(slots=True)
class ServiceDescriptor(SerializableDataclass):
    service_id: str
    domain: str
    owner: str
    version: str
    summary: str
    exposes: list[str]
    resource_profile: ResourceProfile
    config_schema: list[ConfigFieldSpec] = field(default_factory=list)
    health_checks: list[HealthCheckSpec] = field(default_factory=list)
    artifact_capabilities: ArtifactCapability = field(default_factory=ArtifactCapability)
    job_capabilities: list[JobCapability] = field(default_factory=list)
    endpoints: list[ServiceEndpoint] = field(default_factory=list)
    runtime: ServiceRuntimeSpec | None = None
    models: list[ModelRef] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
