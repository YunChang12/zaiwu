"""Service registry with contract validation and catalog access."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from zaiwu.platform.models import ModelRef, ServiceDescriptor
from zaiwu.platform.registry.catalog import build_platform_service_catalog, build_service_catalog
from zaiwu.platform.registry.discovery import discover_service_descriptors


class ServiceRegistry:
    """In-memory service registry with lightweight validation."""

    def __init__(self, descriptors: list[ServiceDescriptor]) -> None:
        self._ordered = list(descriptors)
        self._services = {descriptor.service_id: descriptor for descriptor in descriptors}
        self.validate()

    def validate(self) -> None:
        if len(self._ordered) != len(self._services):
            raise ValueError("Service ids must be unique.")
        for descriptor in self._ordered:
            if not descriptor.service_id or "." not in descriptor.service_id:
                raise ValueError(f"Invalid service_id: {descriptor.service_id!r}")
            if descriptor.domain not in descriptor.service_id:
                raise ValueError(
                    f"Service {descriptor.service_id!r} must include its domain {descriptor.domain!r}."
                )
            if not descriptor.owner:
                raise ValueError(f"Service {descriptor.service_id!r} is missing owner.")
            if not descriptor.exposes:
                raise ValueError(f"Service {descriptor.service_id!r} must expose at least one interface.")
            if descriptor.runtime and not descriptor.runtime.module:
                raise ValueError(f"Service {descriptor.service_id!r} runtime is missing module.")

    def list_services(self, domain: str | None = None, expose: str | None = None) -> list[ServiceDescriptor]:
        services = self._ordered
        if domain is not None:
            services = [descriptor for descriptor in services if descriptor.domain == domain]
        if expose is not None:
            services = [descriptor for descriptor in services if expose in descriptor.exposes]
        return list(services)

    def get_service(self, service_id: str) -> ServiceDescriptor | None:
        return self._services.get(service_id)

    def catalog_snapshot(self) -> list[dict[str, Any]]:
        return [descriptor.to_dict() for descriptor in self._ordered]

    def list_models(self) -> list[ModelRef]:
        models: list[ModelRef] = []
        for descriptor in self._ordered:
            models.extend(descriptor.models)
        return models

    def runtime_summary(self) -> list[dict[str, Any]]:
        summary: list[dict[str, Any]] = []
        for descriptor in self._ordered:
            runtime = descriptor.runtime
            if runtime is None:
                continue
            summary.append(
                {
                    "service_id": descriptor.service_id,
                    "module": runtime.module,
                    "required_config_key": runtime.required_config_key,
                    "default_internal_port": runtime.default_internal_port,
                    "execution_targets": descriptor.resource_profile.execution_targets,
                }
            )
        return summary

    def list_job_handlers(self) -> list[str]:
        handlers: list[str] = []
        for descriptor in self._ordered:
            for capability in descriptor.job_capabilities:
                handlers.append(f"{descriptor.service_id}.{capability.name}")
        return sorted(handlers)

    def supports_job_handler(self, handler_name: str) -> bool:
        if handler_name in self.list_job_handlers():
            return True
        if handler_name in {"registry.snapshot", "artifacts.cleanup"}:
            return True
        return False

    def iter_launchable_services(self, domain: str | None = None) -> list[ServiceDescriptor]:
        services = self.list_services(domain=domain)
        return [descriptor for descriptor in services if descriptor.runtime is not None]

    def list_owners(self) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for descriptor in self._ordered:
            grouped[descriptor.owner].append(descriptor.service_id)
        return dict(grouped)


def build_default_registry() -> ServiceRegistry:
    static_services = build_service_catalog()
    discovered = discover_service_descriptors(
        existing_service_ids={descriptor.service_id for descriptor in static_services},
    )
    return ServiceRegistry(static_services + discovered + build_platform_service_catalog())
