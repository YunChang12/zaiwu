import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zaiwu.platform.config import DEFAULT_SERVICE_DOMAIN
from zaiwu.platform.models import ExecutionContext, JobSpec
from zaiwu.platform.storage import ArtifactStore
from zaiwu.platform.jobs.manager import JobManager
from zaiwu.platform.registry import build_default_registry
from zaiwu.platform.service_manager import DEFAULT_RUN_GROUP
from zaiwu.transports.http.gateway import GatewayApplication, resolve_gateway_bind


class StorageJobsGatewayTests(unittest.TestCase):
    def test_artifact_store_save_list_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArtifactStore(storage_dir=temp_dir, max_upload_mb=1, file_ttl_hours=24)
            artifact = store.save_bytes(b"hello", filename="note.txt", owner="tests")

            fetched = store.get_artifact(artifact.artifact_id)
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched.name, artifact.name)
            self.assertEqual(len(store.list_artifacts()), 1)

            self.assertTrue(store.delete_artifact(artifact.artifact_id))
            self.assertEqual(store.list_artifacts(), [])

    def test_job_manager_runs_registered_handler(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = JobManager(state_dir=temp_dir)
            manager.register_handler("test.echo", lambda spec, _: {"payload": spec.payload})
            record = manager.submit(JobSpec(handler="test.echo", payload={"x": 1}), execution_context=ExecutionContext())

            deadline = time.time() + 3
            while time.time() < deadline:
                current = manager.get_job(record.spec.job_id)
                if current is not None and current.status == "succeeded":
                    self.assertEqual(current.result["payload"], {"x": 1})
                    return
                time.sleep(0.05)
            self.fail("Timed out waiting for job completion")

    def test_job_manager_supports_external_worker_claim_completion_and_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            submitter = JobManager(state_dir=temp_dir)
            worker = JobManager(state_dir=temp_dir)

            record = submitter.submit(
                JobSpec(
                    handler=f"{DEFAULT_SERVICE_DOMAIN}.depth_anything3.estimate_from_dir",
                    payload={"frames_dir": "/tmp/frames"},
                ),
                execution_context=ExecutionContext(target="local"),
                enqueue_only=True,
            )
            self.assertEqual(record.status, "queued")

            claimed = worker.claim_next(
                [f"{DEFAULT_SERVICE_DOMAIN}.depth_anything3.estimate_from_dir"],
                worker_id="depth-worker",
                execution_context=ExecutionContext(target="gpu-host"),
                lease_seconds=5,
            )
            self.assertIsNotNone(claimed)
            self.assertEqual(claimed.status, "running")
            self.assertEqual(claimed.assigned_to, "depth-worker")

            refreshed = submitter.get_job(record.spec.job_id)
            self.assertIsNotNone(refreshed)
            self.assertEqual(refreshed.status, "running")

            worker.complete_job(
                record.spec.job_id,
                result={"output_file_id": "outputs/depth.npy"},
                worker_id="depth-worker",
            )
            finished = submitter.get_job(record.spec.job_id)
            self.assertIsNotNone(finished)
            self.assertEqual(finished.status, "succeeded")
            self.assertEqual(finished.result["output_file_id"], "outputs/depth.npy")

    def test_gateway_exposes_platform_resources(self) -> None:
        with tempfile.TemporaryDirectory() as artifacts_dir, tempfile.TemporaryDirectory() as jobs_dir:
            registry = build_default_registry()
            jobs = JobManager(state_dir=jobs_dir)
            store = ArtifactStore(storage_dir=artifacts_dir, max_upload_mb=1, file_ttl_hours=24)
            app = GatewayApplication(registry=registry, jobs=jobs, artifacts=store)

            status, _, payload = app.handle_request("GET", "/api/v1/services")
            self.assertEqual(status, 200)
            services_payload = json.loads(payload.decode("utf-8"))
            self.assertGreaterEqual(len(services_payload["items"]), 10)

            status, _, payload = app.handle_request("GET", "/api/v1/models")
            self.assertEqual(status, 200)
            models_payload = json.loads(payload.decode("utf-8"))
            self.assertGreaterEqual(len(models_payload["items"]), 1)

            status, _, payload = app.handle_request("POST", "/api/v1/jobs", json.dumps({"handler": "registry.snapshot"}).encode("utf-8"))
            self.assertEqual(status, 202)
            job_payload = json.loads(payload.decode("utf-8"))
            job_id = job_payload["spec"]["job_id"]

            deadline = time.time() + 3
            while time.time() < deadline:
                status, _, payload = app.handle_request("GET", f"/api/v1/jobs/{job_id}")
                self.assertEqual(status, 200)
                current = json.loads(payload.decode("utf-8"))
                if current["status"] == "succeeded":
                    self.assertIn("catalog", current["result"])
                    break
                time.sleep(0.05)
            else:
                self.fail("Timed out waiting for gateway job completion")

            status, _, payload = app.handle_request("GET", "/healthz")
            self.assertEqual(status, 200)
            health_payload = json.loads(payload.decode("utf-8"))
            self.assertTrue(health_payload["ok"])

    def test_gateway_exposes_worker_state_json_and_dashboard(self) -> None:
        with (
            tempfile.TemporaryDirectory() as artifacts_dir,
            tempfile.TemporaryDirectory() as jobs_dir,
            tempfile.TemporaryDirectory() as runs_root,
        ):
            registry = build_default_registry()
            jobs = JobManager(state_dir=jobs_dir)
            store = ArtifactStore(storage_dir=artifacts_dir, max_upload_mb=1, file_ttl_hours=24)

            run_dir = Path(runs_root) / DEFAULT_RUN_GROUP
            run_dir.mkdir(parents=True, exist_ok=True)
            pid = os.getpid()
            label = "depth_anything3"
            (run_dir / f"{label}.supervisor.pid").write_text(str(pid), encoding="utf-8")
            (run_dir / f"{label}.pid").write_text(str(pid), encoding="utf-8")
            (run_dir / f"{label}.state.json").write_text(
                json.dumps(
                    {
                        "label": label,
                        "module": "zaiwu.services.depth_anything3.server",
                        "desired_state": "running",
                        "status": "running",
                        "ready": True,
                        "ready_port": 19001,
                        "launch_count": 3,
                        "restart_count": 1,
                        "heartbeat_at": "2026-04-21T08:00:00Z",
                        "updated_at": "2026-04-21T08:00:03Z",
                        "log_path": f"/tmp/zaiwu/runs/{DEFAULT_RUN_GROUP}/logs/depth_anything3.log",
                    },
                    ensure_ascii=True,
                ),
                encoding="utf-8",
            )

            app = GatewayApplication(
                registry=registry,
                jobs=jobs,
                artifacts=store,
                worker_run_root=runs_root,
                worker_refresh_seconds=3,
            )

            status, headers, payload = app.handle_request("GET", "/api/v1/workers")
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
            workers_payload = json.loads(payload.decode("utf-8"))
            self.assertGreaterEqual(workers_payload["summary"]["total"], 10)
            self.assertEqual(workers_payload["summary"]["running"], 1)
            depth_item = next(item for item in workers_payload["items"] if item["label"] == label)
            self.assertEqual(depth_item["run_group"], DEFAULT_RUN_GROUP)
            self.assertEqual(depth_item["service_id"], f"{DEFAULT_SERVICE_DOMAIN}.depth_anything3")
            self.assertIsInstance(depth_item["details"], dict)
            self.assertIn("job_handlers", depth_item["details"])
            self.assertGreaterEqual(workers_payload["summary"]["unstarted"], 1)
            self.assertIn("gpu", workers_payload)

            status, headers, payload = app.handle_request("GET", "/workers")
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "text/html; charset=utf-8")
            html = payload.decode("utf-8")
            self.assertIn("Worker Observatory", html)
            self.assertIn("API & Usage", html)
            self.assertIn("Control", html)
            self.assertIn("GPU Mem Used", html)
            self.assertIn("/upload", html)
            self.assertIn("/api/v1/workers", html)
            self.assertIn(label, html)
            self.assertIn("/api/v1/workers/actions/start", html)
            self.assertIn("/api/v1/workers/actions/restart", html)
            self.assertIn("/api/v1/workers/logs", html)

    def test_gateway_exposes_worker_logs_and_actions(self) -> None:
        with tempfile.TemporaryDirectory() as artifacts_dir, tempfile.TemporaryDirectory() as jobs_dir:
            registry = build_default_registry()
            jobs = JobManager(state_dir=jobs_dir)
            store = ArtifactStore(storage_dir=artifacts_dir, max_upload_mb=1, file_ttl_hours=24)
            app = GatewayApplication(registry=registry, jobs=jobs, artifacts=store)

            with (
                mock.patch("zaiwu.transports.http.gateway.read_gpu_metrics") as mocked_gpu,
                mock.patch("zaiwu.transports.http.gateway.read_worker_log") as mocked_log,
                mock.patch("zaiwu.transports.http.gateway.start_registered_service") as mocked_start,
                mock.patch("zaiwu.transports.http.gateway.stop_supervised_worker") as mocked_stop,
                mock.patch("zaiwu.transports.http.gateway.restart_supervised_worker") as mocked_restart,
            ):
                mocked_gpu.return_value = {
                    "available": True,
                    "items": [
                        {
                            "index": 0,
                            "name": "NVIDIA H800",
                            "gpu_utilization": 12.0,
                            "memory_bandwidth_utilization": 34.0,
                            "memory_utilization": 34.0,
                            "memory_used_percent": 13.1,
                            "memory_used_gb": 10.5,
                            "memory_total_gb": 80.0,
                        }
                    ],
                    "error": None,
                }
                mocked_log.return_value = {
                    "label": "depth_anything3",
                    "run_group": DEFAULT_RUN_GROUP,
                    "kind": "worker",
                    "log_path": f"/tmp/zaiwu/runs/{DEFAULT_RUN_GROUP}/logs/depth_anything3.log",
                    "truncated": False,
                    "content": "worker ready",
                }
                mocked_stop.return_value = {"ok": True, "action": "stop", "label": "depth_anything3", "run_group": DEFAULT_RUN_GROUP}
                mocked_restart.return_value = {"ok": True, "action": "restart", "label": "depth_anything3", "run_group": DEFAULT_RUN_GROUP}
                mocked_start.return_value = {
                    "ok": True,
                    "status": "started",
                    "service_id": f"{DEFAULT_SERVICE_DOMAIN}.depth_anything3",
                }

                status, headers, payload = app.handle_request(
                    "GET",
                    f"/api/v1/workers/logs?run_group={DEFAULT_RUN_GROUP}&label=depth_anything3&kind=worker",
                )
                self.assertEqual(status, 200)
                self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
                logs_payload = json.loads(payload.decode("utf-8"))
                self.assertEqual(logs_payload["content"], "worker ready")
                mocked_log.assert_called_once()

                status, _, payload = app.handle_request(
                    "POST",
                    "/api/v1/workers/actions/stop",
                    json.dumps({"run_group": DEFAULT_RUN_GROUP, "label": "depth_anything3"}).encode("utf-8"),
                )
                self.assertEqual(status, 200)
                stop_payload = json.loads(payload.decode("utf-8"))
                self.assertEqual(stop_payload["action"], "stop")
                mocked_stop.assert_called_once()

                status, _, payload = app.handle_request(
                    "POST",
                    "/api/v1/workers/actions/restart",
                    json.dumps({"run_group": DEFAULT_RUN_GROUP, "label": "depth_anything3"}).encode("utf-8"),
                )
                self.assertEqual(status, 200)
                restart_payload = json.loads(payload.decode("utf-8"))
                self.assertEqual(restart_payload["action"], "restart")
                mocked_restart.assert_called_once()

                status, _, payload = app.handle_request(
                    "POST",
                    "/api/v1/workers/actions/start",
                    json.dumps(
                        {"run_group": DEFAULT_RUN_GROUP, "service_id": f"{DEFAULT_SERVICE_DOMAIN}.depth_anything3"}
                    ).encode("utf-8"),
                )
                self.assertEqual(status, 200)
                start_payload = json.loads(payload.decode("utf-8"))
                self.assertEqual(start_payload["status"], "started")
                mocked_start.assert_called_once()

    def test_gateway_exposes_shared_upload_and_download_routes(self) -> None:
        with tempfile.TemporaryDirectory() as artifacts_dir, tempfile.TemporaryDirectory() as jobs_dir:
            registry = build_default_registry()
            jobs = JobManager(state_dir=jobs_dir)
            store = ArtifactStore(storage_dir=artifacts_dir, max_upload_mb=1, file_ttl_hours=24)
            app = GatewayApplication(registry=registry, jobs=jobs, artifacts=store)

            status, headers, payload = app.handle_request("POST", "/upload?filename=clip.mp4", b"fixture-video")
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
            upload_payload = json.loads(payload.decode("utf-8"))
            file_id = upload_payload["file_id"]
            self.assertTrue(file_id.startswith("uploads/"))

            status, _, payload = app.handle_request("GET", "/files")
            self.assertEqual(status, 200)
            files_payload = json.loads(payload.decode("utf-8"))
            self.assertEqual(len(files_payload["items"]), 1)
            self.assertEqual(files_payload["items"][0]["file_id"], file_id)

            status, headers, payload = app.handle_request("GET", f"/download/{file_id}")
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "video/mp4")
            self.assertEqual(payload, b"fixture-video")

            status, _, payload = app.handle_request("DELETE", f"/files/{file_id}")
            self.assertEqual(status, 200)
            delete_payload = json.loads(payload.decode("utf-8"))
            self.assertTrue(delete_payload["ok"])

    def test_gateway_reads_and_writes_service_config(self) -> None:
        with (
            tempfile.TemporaryDirectory() as artifacts_dir,
            tempfile.TemporaryDirectory() as jobs_dir,
            tempfile.TemporaryDirectory() as temp_dir,
        ):
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                """
[services.global]
max_upload_mb = 128

[services.depth_anything3]
enabled = true
device = "cuda"
                """.strip()
                + "\n",
                encoding="utf-8",
            )

            registry = build_default_registry()
            jobs = JobManager(state_dir=jobs_dir)
            store = ArtifactStore(storage_dir=artifacts_dir, max_upload_mb=1, file_ttl_hours=24)
            app = GatewayApplication(
                registry=registry,
                jobs=jobs,
                artifacts=store,
                config_path=str(config_path),
            )

            status, _, payload = app.handle_request("GET", "/api/v1/config/services/depth_anything3")
            self.assertEqual(status, 200)
            config_payload = json.loads(payload.decode("utf-8"))
            self.assertEqual(config_payload["section"], "services.depth_anything3")
            self.assertEqual(config_payload["values"]["device"], "cuda")
            self.assertEqual(config_payload["effective_values"]["max_upload_mb"], 128)

            with mock.patch("zaiwu.transports.http.gateway.restart_supervised_worker") as mocked_restart:
                mocked_restart.return_value = {"ok": True, "action": "restart", "label": "depth_anything3"}
                status, _, payload = app.handle_request(
                    "POST",
                    "/api/v1/config/services/depth_anything3",
                    json.dumps(
                        {
                            "service_id": f"{DEFAULT_SERVICE_DOMAIN}.depth_anything3",
                            "run_group": DEFAULT_RUN_GROUP,
                            "restart": True,
                            "values": {
                                "enabled": True,
                                "device": "cpu",
                                "warm_model": True,
                                "job_poll_interval": 2.0,
                            },
                        }
                    ).encode("utf-8"),
                )
            self.assertEqual(status, 200)
            saved_payload = json.loads(payload.decode("utf-8"))
            self.assertEqual(saved_payload["values"]["device"], "cpu")
            self.assertEqual(saved_payload["effective_values"]["device"], "cpu")
            self.assertTrue(saved_payload["restart"]["ok"])
            mocked_restart.assert_called_once()
            saved_text = config_path.read_text(encoding="utf-8")
            self.assertIn("[services.depth_anything3]", saved_text)
            self.assertIn('device = "cpu"', saved_text)

    def test_gateway_bind_uses_config_by_default_and_cli_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                """
[gateway.global]
host = "0.0.0.0"
port = 6006
                """.strip()
                + "\n",
                encoding="utf-8",
            )

            self.assertEqual(resolve_gateway_bind(str(config_path)), ("0.0.0.0", 6006))
            self.assertEqual(resolve_gateway_bind(str(config_path), host_override="127.0.0.1"), ("127.0.0.1", 6006))
            self.assertEqual(resolve_gateway_bind(str(config_path), port_override=7007), ("0.0.0.0", 7007))

    def test_gateway_accepts_registry_backed_external_handler_submission(self) -> None:
        with tempfile.TemporaryDirectory() as artifacts_dir, tempfile.TemporaryDirectory() as jobs_dir:
            registry = build_default_registry()
            jobs = JobManager(state_dir=jobs_dir)
            store = ArtifactStore(storage_dir=artifacts_dir, max_upload_mb=1, file_ttl_hours=24)
            app = GatewayApplication(registry=registry, jobs=jobs, artifacts=store)

            status, _, payload = app.handle_request(
                "POST",
                "/api/v1/jobs",
                json.dumps(
                    {
                        "handler": f"{DEFAULT_SERVICE_DOMAIN}.depth_anything3.estimate_from_video",
                        "payload": {"video_file_id": "uploads/demo.mp4", "sample_every_n": 2},
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(status, 202)
            job_payload = json.loads(payload.decode("utf-8"))
            self.assertEqual(job_payload["status"], "queued")
            self.assertEqual(
                job_payload["spec"]["handler"],
                f"{DEFAULT_SERVICE_DOMAIN}.depth_anything3.estimate_from_video",
            )

            worker = JobManager(state_dir=jobs_dir)
            claimed = worker.claim_next(
                [f"{DEFAULT_SERVICE_DOMAIN}.depth_anything3.estimate_from_video"],
                worker_id="depth-worker",
                execution_context=ExecutionContext(target="local"),
                lease_seconds=5,
            )
            self.assertIsNotNone(claimed)
            self.assertEqual(claimed.spec.payload["sample_every_n"], 2)


if __name__ == "__main__":
    unittest.main()
