import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zaiwu.platform.runtime import (
    is_process_running,
    launch_supervisor_process,
    load_supervisor_state,
    read_gpu_metrics,
    read_worker_log,
    restart_supervised_worker,
    stop_supervised_worker,
    terminate_process,
)
from zaiwu.platform.service_manager import DEFAULT_RUN_GROUP


def _wait_for_state(run_dir: str, label: str, predicate, timeout: float = 8.0) -> dict[str, object]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = load_supervisor_state(run_dir, label)
        if state is not None and predicate(state):
            return state
        time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for state of {label}")


def _cleanup_supervisor(run_dir: str, label: str, proc) -> None:
    try:
        terminate_process(proc, timeout=3.0)
    except Exception:
        pass

    state = load_supervisor_state(run_dir, label)
    if state is None:
        return

    supervisor_pid = state.get("supervisor_pid")
    if isinstance(supervisor_pid, int) and is_process_running(supervisor_pid):
        try:
            os.kill(supervisor_pid, 15)
        except OSError:
            pass

    worker_pid = state.get("worker_pid")
    if isinstance(worker_pid, int) and is_process_running(worker_pid):
        try:
            os.kill(worker_pid, 15)
        except OSError:
            pass


class WorkerSupervisorTests(unittest.TestCase):
    def test_read_gpu_metrics_reports_memory_used_percent(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["nvidia-smi"],
            returncode=0,
            stdout="0, NVIDIA H800 PCIe, 0, 0, 10240, 81920, 71680, 32\n",
            stderr="",
        )
        with mock.patch("zaiwu.platform.runtime.subprocess.run", return_value=completed) as mocked_run:
            payload = read_gpu_metrics()

        mocked_run.assert_called_once()
        self.assertTrue(payload["available"])
        self.assertEqual(len(payload["items"]), 1)
        item = payload["items"][0]
        self.assertEqual(item["gpu_utilization"], 0.0)
        self.assertEqual(item["memory_bandwidth_utilization"], 0.0)
        self.assertEqual(item["memory_used_mb"], 10240.0)
        self.assertEqual(item["memory_total_mb"], 81920.0)
        self.assertEqual(item["memory_used_percent"], 12.5)

    def test_duplicate_supervisor_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "run"
            log_dir = Path(temp_dir) / "logs"
            counter_file = Path(temp_dir) / "counter.txt"

            proc1 = launch_supervisor_process(
                label="fixture",
                module="tests.fixtures.supervised_worker",
                args=["--counter-file", str(counter_file)],
                run_dir=str(run_dir),
                log_dir=str(log_dir),
                cwd=str(ROOT),
                restart_delay_min=0.2,
                restart_delay_max=0.5,
                poll_interval=0.1,
            )
            proc2 = None
            try:
                state1 = _wait_for_state(str(run_dir), "fixture", lambda item: item.get("status") == "running")
                self.assertTrue(state1.get("supervisor_alive"))
                self.assertTrue(state1.get("worker_alive"))

                proc2 = launch_supervisor_process(
                    label="fixture",
                    module="tests.fixtures.supervised_worker",
                    args=["--counter-file", str(counter_file)],
                    run_dir=str(run_dir),
                    log_dir=str(log_dir),
                    cwd=str(ROOT),
                    restart_delay_min=0.2,
                    restart_delay_max=0.5,
                    poll_interval=0.1,
                )
                exit_code = proc2.wait(timeout=5)
                self.assertEqual(exit_code, 2)

                state2 = load_supervisor_state(str(run_dir), "fixture")
                self.assertIsNotNone(state2)
                self.assertEqual(state2["status"], "running")
                self.assertTrue(state2["supervisor_alive"])
                self.assertTrue(state2["worker_alive"])
            finally:
                if proc2 is not None:
                    _cleanup_supervisor(str(run_dir), "fixture", proc2)
                _cleanup_supervisor(str(run_dir), "fixture", proc1)

    def test_worker_is_restarted_after_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "run"
            log_dir = Path(temp_dir) / "logs"
            counter_file = Path(temp_dir) / "counter.txt"

            proc = launch_supervisor_process(
                label="flaky",
                module="tests.fixtures.supervised_worker",
                args=[
                    "--counter-file",
                    str(counter_file),
                    "--failures-before-ready",
                    "1",
                ],
                run_dir=str(run_dir),
                log_dir=str(log_dir),
                cwd=str(ROOT),
                restart_delay_min=0.2,
                restart_delay_max=0.5,
                poll_interval=0.1,
            )
            try:
                state = _wait_for_state(
                    str(run_dir),
                    "flaky",
                    lambda item: (
                        item.get("status") == "running"
                        and int(item.get("restart_count", 0)) >= 1
                        and int(item.get("launch_count", 0)) >= 2
                    ),
                    timeout=10.0,
                )
                self.assertTrue(state.get("supervisor_alive"))
                self.assertTrue(state.get("worker_alive"))
                self.assertGreaterEqual(int(state.get("launch_count", 0)), 2)
            finally:
                _cleanup_supervisor(str(run_dir), "flaky", proc)

    def test_runtime_helpers_expose_logs_and_control_supervised_worker(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_root = Path(temp_dir) / "runs"
            run_dir = run_root / DEFAULT_RUN_GROUP
            log_dir = run_dir / "logs"
            counter_file = Path(temp_dir) / "counter.txt"

            proc = launch_supervisor_process(
                label="ops-fixture",
                module="tests.fixtures.supervised_worker",
                args=["--counter-file", str(counter_file)],
                run_dir=str(run_dir),
                log_dir=str(log_dir),
                cwd=str(ROOT),
                restart_delay_min=0.2,
                restart_delay_max=0.5,
                poll_interval=0.1,
            )
            try:
                state = _wait_for_state(
                    str(run_dir),
                    "ops-fixture",
                    lambda item: item.get("status") == "running" and item.get("worker_alive"),
                )
                self.assertTrue(state.get("supervisor_alive"))

                log_payload = read_worker_log(str(run_root), DEFAULT_RUN_GROUP, "ops-fixture", kind="worker")
                self.assertEqual(log_payload["kind"], "worker")
                self.assertIn("Starting ops-fixture", log_payload["content"])

                restarted = restart_supervised_worker(str(run_root), DEFAULT_RUN_GROUP, "ops-fixture")
                self.assertTrue(restarted["ok"])
                restarted_state = _wait_for_state(
                    str(run_dir),
                    "ops-fixture",
                    lambda item: item.get("status") == "running" and item.get("worker_alive"),
                    timeout=10.0,
                )
                self.assertTrue(restarted_state.get("supervisor_alive"))
                self.assertGreaterEqual(int(counter_file.read_text(encoding="utf-8").strip()), 2)

                stopped = stop_supervised_worker(str(run_root), DEFAULT_RUN_GROUP, "ops-fixture")
                self.assertTrue(stopped["ok"])
                deadline = time.time() + 5
                while time.time() < deadline:
                    current = load_supervisor_state(str(run_dir), "ops-fixture")
                    if current is None or (
                        not current.get("supervisor_alive") and not current.get("worker_alive")
                    ):
                        break
                    time.sleep(0.1)
                else:
                    self.fail("Timed out waiting for worker to stop")
            finally:
                _cleanup_supervisor(str(run_dir), "ops-fixture", proc)


if __name__ == "__main__":
    unittest.main()
