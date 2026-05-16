"""Dynamic service discovery for packages under ``zaiwu.services``."""
from __future__ import annotations

import importlib
import runpy
from pathlib import Path
from typing import Any

from zaiwu.platform.config import DEFAULT_SERVICE_DOMAIN
from zaiwu.platform.models import (
    ArtifactCapability,
    ConfigFieldSpec,
    HealthCheckSpec,
    ResourceProfile,
    ServiceDescriptor,
    ServiceRuntimeSpec,
)

DISCOVERED_PORT_BASE = 19015


def _default_health_checks() -> list[HealthCheckSpec]:
    return [
        HealthCheckSpec(name="process", kind="process"),
        HealthCheckSpec(name="readiness", kind="mcp_sse", target="/sse"),
        HealthCheckSpec(name="artifact_storage", kind="filesystem", target="storage_dir"),
    ]


def _default_artifact_capability() -> ArtifactCapability:
    return ArtifactCapability(
        input_modes=["artifact_ref", "local_path"],
        output_modes=["artifact_ref"],
        reference_kinds=["artifact_ref", "file_id"],
        default_ttl_hours=24.0,
    )


def _services_root() -> Path:
    return Path(__file__).resolve().parents[2] / "services"


def _load_service_metadata(package_name: str, package_dir: Path) -> dict[str, Any]:
    init_file = package_dir / "__init__.py"
    if init_file.exists():
        try:
            namespace = runpy.run_path(str(init_file))
        except Exception:
            namespace = {}
        raw = namespace.get("SERVICE_METADATA")
        if isinstance(raw, dict):
            return dict(raw)
    try:
        package = importlib.import_module(package_name)
    except Exception:
        return {}
    raw = getattr(package, "SERVICE_METADATA", None)
    return dict(raw) if isinstance(raw, dict) else {}


def discover_service_descriptors(
    *,
    services_root: Path | None = None,
    existing_service_ids: set[str] | None = None,
    owner: str = "team-infra",
    version: str = "0.1.0",
) -> list[ServiceDescriptor]:
    """Build descriptors for service packages not already in the static catalog."""
    root = services_root or _services_root()
    existing = set(existing_service_ids or set())
    descriptors: list[ServiceDescriptor] = []
    next_port = DISCOVERED_PORT_BASE

    for entry in sorted(root.iterdir(), key=lambda path: path.name):
        if not entry.is_dir() or entry.name.startswith("_") or entry.name in {"common", "__pycache__"}:
            continue
        if not (entry / "server.py").exists():
            continue

        package_name = f"zaiwu.services.{entry.name}"
        metadata = _load_service_metadata(package_name, entry)
        service_id = str(metadata.get("service_id") or f"{DEFAULT_SERVICE_DOMAIN}.{entry.name}")
        if service_id in existing:
            continue
        existing.add(service_id)

        domain = str(metadata.get("domain") or DEFAULT_SERVICE_DOMAIN)
        exposes_raw = metadata.get("exposes")
        exposes = list(exposes_raw) if isinstance(exposes_raw, list) and exposes_raw else ["mcp"]

        profile_data = metadata.get("resource_profile")
        if isinstance(profile_data, dict):
            resource_profile = ResourceProfile(**profile_data)
        else:
            resource_profile = ResourceProfile(
                gpu="optional",
                execution_targets=["local", "gpu-host", "remote-runner"],
            )

        runtime_data = metadata.get("runtime")
        if isinstance(runtime_data, dict):
            runtime = ServiceRuntimeSpec(
                module=str(runtime_data.get("module") or f"{package_name}.server"),
                required_config_key=runtime_data.get("required_config_key", "enabled"),
                dependency_url_args=dict(runtime_data.get("dependency_url_args") or {}),
                tool_rename=dict(runtime_data.get("tool_rename") or {}),
                default_internal_port=runtime_data.get("default_internal_port", next_port),
            )
        else:
            runtime = ServiceRuntimeSpec(
                module=f"{package_name}.server",
                required_config_key="enabled",
                default_internal_port=next_port,
            )
        next_port = max(next_port + 1, int(runtime.default_internal_port or next_port) + 1)

        config_schema = [
            ConfigFieldSpec(name="enabled", description="Enable and auto-register this service", required=False, default=False),
            ConfigFieldSpec(name="autostart", description="Autostart this service under the platform daemon", required=False, default=False),
        ]
        extra_config = metadata.get("config_schema")
        if isinstance(extra_config, list):
            for item in extra_config:
                if isinstance(item, ConfigFieldSpec):
                    config_schema.append(item)
                elif isinstance(item, dict) and item.get("name"):
                    config_schema.append(ConfigFieldSpec(**item))

        health_checks = _default_health_checks()
        extra_checks = metadata.get("health_checks")
        if isinstance(extra_checks, list) and extra_checks:
            parsed_checks: list[HealthCheckSpec] = []
            for item in extra_checks:
                if isinstance(item, HealthCheckSpec):
                    parsed_checks.append(item)
                elif isinstance(item, dict) and item.get("name") and item.get("kind"):
                    parsed_checks.append(HealthCheckSpec(**item))
            if parsed_checks:
                health_checks = parsed_checks

        tags = ["ai-platform", DEFAULT_SERVICE_DOMAIN, "discovered"]
        extra_tags = metadata.get("tags")
        if isinstance(extra_tags, list):
            for tag in extra_tags:
                text = str(tag)
                if text not in tags:
                    tags.append(text)

        descriptor = ServiceDescriptor(
            service_id=service_id,
            domain=domain,
            owner=str(metadata.get("owner") or owner),
            version=str(metadata.get("version") or version),
            summary=str(metadata.get("summary") or f"Discovered service package {entry.name}."),
            exposes=exposes,
            resource_profile=resource_profile,
            config_schema=config_schema,
            health_checks=health_checks,
            artifact_capabilities=_default_artifact_capability(),
            runtime=runtime,
            tags=tags,
            metadata={
                "discovered": True,
                "services_root": str(root),
                "service_dir": str(entry),
                **(dict(metadata.get("metadata")) if isinstance(metadata.get("metadata"), dict) else {}),
            },
        )
        descriptors.append(descriptor)

    return descriptors
