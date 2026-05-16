"""Config helpers shared by Zaiwu service modules."""
from __future__ import annotations

from typing import Any

from zaiwu.platform.config import DEFAULT_CONFIG_PATH, DEFAULT_SERVICE_DOMAIN, load_config as _load_config
from zaiwu.platform.config import load_layered_config


def load_config(config_path: str | None, section: str) -> dict[str, Any]:
    """Load a raw config section without layered overrides."""
    return _load_config(config_path, section)


def load_service_config(
    config_path: str | None,
    service: str,
    *,
    domain: str = DEFAULT_SERVICE_DOMAIN,
    environment: str | None = None,
) -> dict[str, Any]:
    """Load merged config for a service domain."""
    return load_layered_config(
        config_path,
        domain=domain,
        service=service,
        environment=environment,
    )


__all__ = ["DEFAULT_CONFIG_PATH", "load_config", "load_service_config"]
