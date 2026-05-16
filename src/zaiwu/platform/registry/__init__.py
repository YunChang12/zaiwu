"""Service registry and catalog helpers for Zaiwu."""

from zaiwu.platform.registry.catalog import build_platform_service_catalog, build_service_catalog
from zaiwu.platform.registry.discovery import discover_service_descriptors
from zaiwu.platform.registry.service_registry import ServiceRegistry, build_default_registry

__all__ = [
    "ServiceRegistry",
    "build_default_registry",
    "build_service_catalog",
    "build_platform_service_catalog",
    "discover_service_descriptors",
]
