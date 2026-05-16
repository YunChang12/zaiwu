#!/usr/bin/env bash
set -euo pipefail
python3 - <<"PY"
import os, signal, subprocess, time
patterns = [
    "zaiwu.ops.worker_supervisor",
    "zaiwu.services.",
    "zaiwu-gateway",
    "zaiwu-ops",
]
needles = [
    "/root/autodl-fs/Zaiwu/runtime/config.toml",
    "/root/autodl-fs/Zaiwu/runtime/runs/services",
    "/root/autodl-fs/Zaiwu/runtime/runs/mcp_manager",
    "/tmp/zaiwu/runs/services",
    "/tmp/zaiwu/runs/mcp_manager",
]
current = os.getpid()
try:
    output = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
except Exception:
    output = ""
targets = []
for line in output.splitlines():
    line = line.strip()
    if not line:
        continue
    parts = line.split(None, 1)
    if len(parts) != 2:
        continue
    pid = int(parts[0])
    args = parts[1]
    if pid == current:
        continue
    if not any(pat in args for pat in patterns):
        continue
    if any(needle in args for needle in needles):
        targets.append(pid)
for pid in targets:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
deadline = time.time() + 5
while time.time() < deadline:
    alive = []
    for pid in targets:
        try:
            os.kill(pid, 0)
        except OSError:
            continue
        alive.append(pid)
    if not alive:
        break
    time.sleep(0.1)
for pid in alive if "alive" in locals() else []:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
print(f"stopped {len(targets)} process(es)")
PY
