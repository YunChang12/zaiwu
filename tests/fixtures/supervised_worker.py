"""Simple long-lived worker used by supervisor integration tests."""
from __future__ import annotations

import argparse
import signal
import socket
import sys
import time
from pathlib import Path


RUNNING = True


def _handle_signal(_signum: int, _frame: object) -> None:
    global RUNNING
    RUNNING = False


def _read_counter(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervisor test worker.")
    parser.add_argument("--counter-file", required=True, help="Path used to count launch attempts.")
    parser.add_argument("--failures-before-ready", type=int, default=0, help="Crash this many launches before staying alive.")
    parser.add_argument("--exit-code", type=int, default=23, help="Exit code used for intentional crashes.")
    parser.add_argument("--port", type=int, default=0, help="Optional TCP port to bind when healthy.")
    parser.add_argument("--startup-delay", type=float, default=0.0, help="Optional delay before becoming healthy.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    counter_path = Path(args.counter_file)
    counter_path.parent.mkdir(parents=True, exist_ok=True)
    launches = _read_counter(counter_path) + 1
    counter_path.write_text(str(launches), encoding="utf-8")

    if launches <= args.failures_before_ready:
        return int(args.exit_code)

    if args.startup_delay > 0:
        time.sleep(args.startup_delay)

    sock: socket.socket | None = None
    if args.port:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
        sock.listen()
        sock.settimeout(0.2)

    try:
        while RUNNING:
            if sock is not None:
                try:
                    conn, _ = sock.accept()
                    conn.close()
                except socket.timeout:
                    pass
            time.sleep(0.05)
    finally:
        if sock is not None:
            sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
