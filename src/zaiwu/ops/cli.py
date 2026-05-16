"""Operator-focused inspection and diagnostic commands."""
from __future__ import annotations

import argparse
import json
import platform
import sys

from zaiwu.platform.config import DEFAULT_CONFIG_PATH, load_raw_config
from zaiwu.platform.observability import configure_logging
from zaiwu.platform.runtime import list_supervisor_states
from zaiwu.platform.registry import build_default_registry
from zaiwu.platform.service_manager import reconcile_services, supervise_services


def _doctor(config_path: str | None) -> dict[str, object]:
    path, data = load_raw_config(config_path)
    registry = build_default_registry()
    return {
        "config_path": str(path),
        "config_exists": path.exists(),
        "config_keys": sorted(data.keys()) if isinstance(data, dict) else [],
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "service_count": len(registry.list_services()),
        "owners": registry.list_owners(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zaiwu operator tooling.")
    parser.add_argument("--config", default=None, help=f"Config path (default: {DEFAULT_CONFIG_PATH})")

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("doctor", help="Print environment and registry diagnostics.")
    subparsers.add_parser("catalog", help="Print the service catalog.")
    workers = subparsers.add_parser("workers", help="Print supervised worker state from the local run directory.")
    workers.add_argument("--run-dir", default="/tmp/zaiwu/runs/services", help="Supervisor run directory.")

    reconcile = subparsers.add_parser("reconcile", help="Discover services and autostart eligible ones once.")
    reconcile.add_argument("--environment", default=None, help="Optional environment override.")
    reconcile.add_argument("--run-root", default="/tmp/zaiwu/runs", help="Root directory for supervised service runs.")
    reconcile.add_argument("--run-group", default="services", help="Subdirectory used for managed service runs.")

    supervise = subparsers.add_parser("supervise", help="Continuously reconcile services and keep desired ones running.")
    supervise.add_argument("--environment", default=None, help="Optional environment override.")
    supervise.add_argument("--run-root", default="/tmp/zaiwu/runs", help="Root directory for supervised service runs.")
    supervise.add_argument("--run-group", default="services", help="Subdirectory used for managed service runs.")
    supervise.add_argument("--interval", type=float, default=5.0, help="Reconcile interval in seconds.")

    describe = subparsers.add_parser("describe", help="Describe a single service.")
    describe.add_argument("service_id", help="Full service id, e.g. services.depth_anything3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    registry = build_default_registry()

    if args.command == "doctor":
        print(json.dumps(_doctor(args.config), ensure_ascii=True, indent=2, sort_keys=True))
        return

    if args.command == "catalog":
        print(json.dumps(registry.catalog_snapshot(), ensure_ascii=True, indent=2, sort_keys=True))
        return

    if args.command == "workers":
        print(json.dumps(list_supervisor_states(args.run_dir), ensure_ascii=True, indent=2, sort_keys=True))
        return

    if args.command == "reconcile":
        result = reconcile_services(
            registry=registry,
            config_path=args.config,
            environment=args.environment,
            run_root=args.run_root,
            run_group=args.run_group,
        )
        print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
        return

    if args.command == "supervise":
        supervise_services(
            registry=registry,
            config_path=args.config,
            environment=args.environment,
            run_root=args.run_root,
            run_group=args.run_group,
            interval_seconds=args.interval,
        )
        return

    if args.command == "describe":
        descriptor = registry.get_service(args.service_id)
        if descriptor is None:
            raise SystemExit(f"Unknown service: {args.service_id}")
        print(json.dumps(descriptor.to_dict(), ensure_ascii=True, indent=2, sort_keys=True))
        return


if __name__ == "__main__":
    main()
