"""Layered config loading shared across Zaiwu services."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = "~/.zaiwu/config.toml"
DEFAULT_SERVICE_DOMAIN = "services"
DEFAULT_MODELS_ROOT = "~/.zaiwu/models"


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        logger.warning("TOML support unavailable; config file %s ignored.", path)
        return {}

    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse config %s: %s", path, exc)
        return {}


def _read_table(data: dict[str, Any], dotted_section: str) -> dict[str, Any]:
    current: Any = data
    for part in dotted_section.split("."):
        if not isinstance(current, dict):
            return {}
        current = current.get(part, {})
    if isinstance(current, dict):
        return dict(current)
    return {}


def load_raw_config(config_path: str | None = None) -> tuple[Path, dict[str, Any]]:
    path = Path(config_path or DEFAULT_CONFIG_PATH).expanduser()
    if not path.exists():
        if config_path:
            logger.warning("Config file not found: %s", path)
        return path, {}
    return path, _read_toml(path)


def load_models_config(
    config_path: str | None,
    *,
    environment: str | None = None,
) -> dict[str, Any]:
    """Load layered config for the shared models domain."""
    return load_layered_config(config_path, "models", environment=environment)


def models_root_path(
    config_path: str | None = None,
    *,
    environment: str | None = None,
) -> Path:
    """Return the configured shared model root directory."""
    cfg = load_models_config(config_path, environment=environment)
    raw_root = cfg.get("root", DEFAULT_MODELS_ROOT)
    return Path(str(raw_root)).expanduser().resolve()


def read_config_section(config_path: str | None, section: str) -> dict[str, Any]:
    """Read a raw dotted TOML table without applying layering or fallbacks."""
    _, data = load_raw_config(config_path)
    if not data:
        return {}
    return _read_table(data, section)


def _ensure_table(data: dict[str, Any], dotted_section: str) -> dict[str, Any]:
    current: dict[str, Any] = data
    for part in dotted_section.split("."):
        existing = current.get(part)
        if not isinstance(existing, dict):
            existing = {}
            current[part] = existing
        current = existing
    return current


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        if any(isinstance(item, dict) for item in value):
            raise ValueError("Lists of tables are not supported by the config editor.")
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    raise ValueError(f"Unsupported TOML value: {value!r}")


def _serialize_toml_table(table: dict[str, Any], section: str | None = None) -> list[str]:
    lines: list[str] = []
    scalar_items: list[tuple[str, Any]] = []
    table_items: list[tuple[str, dict[str, Any]]] = []

    for key, value in table.items():
        text_key = str(key)
        if isinstance(value, dict):
            table_items.append((text_key, value))
        else:
            scalar_items.append((text_key, value))

    if section:
        lines.append(f"[{section}]")
    for key, value in scalar_items:
        lines.append(f"{key} = {_format_toml_value(value)}")

    if scalar_items and table_items:
        lines.append("")

    for index, (key, value) in enumerate(table_items):
        child_section = f"{section}.{key}" if section else key
        lines.extend(_serialize_toml_table(value, child_section))
        if index != len(table_items) - 1:
            lines.append("")
    return lines


def _serialize_toml_document(data: dict[str, Any]) -> str:
    lines = _serialize_toml_table(data, None)
    content = "\n".join(lines).rstrip()
    return (content + "\n") if content else ""


def write_config_section(
    config_path: str | None,
    section: str,
    values: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    """Upsert a dotted TOML table and persist the whole config file."""
    if not isinstance(values, dict):
        raise ValueError("Config section values must be an object.")

    path, data = load_raw_config(config_path)
    document = dict(data) if isinstance(data, dict) else {}
    table = _ensure_table(document, section)
    table.clear()
    for key, value in values.items():
        table[str(key)] = value

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_serialize_toml_document(document), encoding="utf-8")
    return path, read_config_section(str(path), section)


def load_config(config_path: str | None, section: str) -> dict[str, Any]:
    """Load a config section without applying domain/environment layering."""
    path, data = load_raw_config(config_path)
    if not data:
        return {}

    candidates = [section]
    if "." not in section:
        candidates.append(f"{DEFAULT_SERVICE_DOMAIN}.{section}")

    merged: dict[str, Any] = {}
    loaded_sections: list[str] = []
    for candidate in candidates:
        table = _read_table(data, candidate)
        if table:
            merged.update(table)
            loaded_sections.append(candidate)

    if loaded_sections:
        logger.info("Loaded [%s] from %s", "], [".join(loaded_sections), path)
    return merged


def load_layered_config(
    config_path: str | None,
    domain: str,
    service: str | None = None,
    environment: str | None = None,
) -> dict[str, Any]:
    """Load config using global/domain/service/environment precedence.

    Merge order:
    - [global]
    - [<domain>.global]
    - [<service>] (legacy flat service section)
    - [<domain>.<service>]
    - [environments.<env>.global]
    - [environments.<env>.<domain>.global]
    - [environments.<env>.<service>] (legacy)
    - [environments.<env>.<domain>.<service>]
    """
    path, data = load_raw_config(config_path)
    if not data:
        return {}

    candidates = [
        "global",
        f"{domain}.global",
    ]
    if service:
        candidates.extend([service, f"{domain}.{service}"])
    if environment:
        env_prefix = f"environments.{environment}"
        candidates.extend(
            [
                f"{env_prefix}.global",
                f"{env_prefix}.{domain}.global",
            ]
        )
        if service:
            candidates.extend([f"{env_prefix}.{service}", f"{env_prefix}.{domain}.{service}"])

    merged: dict[str, Any] = {}
    loaded_sections: list[str] = []
    for candidate in candidates:
        table = _read_table(data, candidate)
        if table:
            merged.update(table)
            loaded_sections.append(candidate)

    if loaded_sections:
        logger.info("Loaded layered config [%s] from %s", "], [".join(loaded_sections), path)
    return merged
