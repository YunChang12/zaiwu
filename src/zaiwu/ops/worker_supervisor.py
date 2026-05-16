"""Detached worker supervisor entry point."""
from __future__ import annotations

import argparse
import os
import sys

from zaiwu.platform.observability import configure_logging
from zaiwu.platform.runtime import ServiceSupervisor


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a long-lived Zaiwu worker under supervision.")
    parser.add_argument("--label", required=True, help="Stable worker label within the run directory.")
    parser.add_argument("--module", required=True, help="Python module to supervise.")
    parser.add_argument("--run-dir", required=True, help="Directory for PID and state files.")
    parser.add_argument("--log-dir", required=True, help="Directory for worker and supervisor logs.")
    parser.add_argument("--venv", default=None, help="Optional virtualenv used for the worker process.")
    parser.add_argument("--cwd", default=None, help="Optional working directory for the worker process.")
    parser.add_argument("--ready-port", type=int, default=None, help="Optional TCP port that indicates readiness.")
    parser.add_argument("--ready-timeout", type=float, default=120.0, help="Seconds to wait for worker readiness.")
    parser.add_argument("--restart-delay-min", type=float, default=1.0, help="Minimum restart backoff in seconds.")
    parser.add_argument("--restart-delay-max", type=float, default=30.0, help="Maximum restart backoff in seconds.")
    parser.add_argument("--poll-interval", type=float, default=1.0, help="Supervisor heartbeat interval.")
    parser.add_argument(
        "--child-arg",
        action="append",
        default=[],
        help="Argument forwarded to the supervised worker. Repeat for multiple args.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging()
    supervisor = ServiceSupervisor(
        label=args.label,
        module=args.module,
        args=list(args.child_arg),
        run_dir=args.run_dir,
        log_dir=args.log_dir,
        venv=args.venv,
        cwd=args.cwd,
        env=os.environ.copy(),
        ready_port=args.ready_port,
        ready_timeout=args.ready_timeout,
        restart_delay_min=args.restart_delay_min,
        restart_delay_max=args.restart_delay_max,
        poll_interval=args.poll_interval,
    )
    return supervisor.run_forever()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
