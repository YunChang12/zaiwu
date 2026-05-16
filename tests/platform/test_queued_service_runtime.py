import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zaiwu.platform.config import DEFAULT_SERVICE_DOMAIN
from zaiwu.platform.jobs.manager import JobManager
from zaiwu.platform.models import ExecutionContext, JobSpec
from zaiwu.services.common import QueuedServiceRuntime


class QueuedServiceRuntimeTests(unittest.TestCase):
    def test_runtime_claims_and_completes_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            submitter = JobManager(state_dir=temp_dir)
            worker_manager = JobManager(state_dir=temp_dir)
            runtime = QueuedServiceRuntime(
                service_id=f"{DEFAULT_SERVICE_DOMAIN}.fixture",
                jobs=worker_manager,
                operations={"echo": lambda value: {"value": value}},
                job_poll_interval=0.05,
                job_lease_seconds=1.0,
            )
            try:
                record = submitter.submit(
                    JobSpec(handler=f"{DEFAULT_SERVICE_DOMAIN}.fixture.echo", payload={"value": 7}),
                    execution_context=ExecutionContext(target="local"),
                    enqueue_only=True,
                )

                deadline = time.time() + 3
                while time.time() < deadline:
                    current = submitter.get_job(record.spec.job_id)
                    if current is not None and current.status == "succeeded":
                        self.assertEqual(current.result, {"value": 7})
                        break
                    time.sleep(0.05)
                else:
                    self.fail("Timed out waiting for queued runtime job completion")

                status = runtime.worker_status()
                self.assertTrue(status["worker_active"])
                self.assertIn(f"{DEFAULT_SERVICE_DOMAIN}.fixture.echo", status["job_handlers"])
                self.assertEqual(status["queue"]["queued"], 0)
            finally:
                runtime.stop()


if __name__ == "__main__":
    unittest.main()
