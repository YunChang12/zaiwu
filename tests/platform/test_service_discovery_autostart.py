import json
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zaiwu.platform.config import DEFAULT_SERVICE_DOMAIN
from zaiwu.platform.models import ResourceProfile, ServiceDescriptor, ServiceRuntimeSpec
from zaiwu.platform.registry.discovery import discover_service_descriptors
from zaiwu.platform.registry.service_registry import ServiceRegistry
from zaiwu.platform.runtime import load_supervisor_state, stop_supervised_worker
from zaiwu.platform.service_manager import _existing_ports, reconcile_services


class ServiceDiscoveryAutostartTests(unittest.TestCase):
    def test_existing_ports_ignores_stale_stopped_workers(self) -> None:
        ports = _existing_ports(
            [
                {
                    "label": "grounding_dino",
                    "args": ["--port", "20005"],
                    "supervisor_alive": False,
                    "worker_alive": False,
                },
                {
                    "label": "sam2",
                    "args": ["--port", "20006"],
                    "supervisor_alive": True,
                    "worker_alive": True,
                },
            ]
        )

        self.assertEqual(ports, {f"{DEFAULT_SERVICE_DOMAIN}.sam2": 20006})

    def test_discovery_builds_descriptor_for_unregistered_service_package(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            services_root = Path(temp_dir)
            package_dir = services_root / "demo_service"
            package_dir.mkdir(parents=True, exist_ok=True)
            (package_dir / "__init__.py").write_text(
                textwrap.dedent(
                    """
                    SERVICE_METADATA = {
                        "summary": "Demo discovered service",
                        "runtime": {
                            "required_config_key": "enabled",
                            "default_internal_port": 19555,
                        },
                        "tags": ["demo"],
                    }
                    """
                ),
                encoding="utf-8",
            )
            (package_dir / "server.py").write_text("# test stub\n", encoding="utf-8")

            descriptors = discover_service_descriptors(
                services_root=services_root,
                existing_service_ids=set(),
            )
            self.assertEqual(len(descriptors), 1)
            descriptor = descriptors[0]
            self.assertEqual(descriptor.service_id, f"{DEFAULT_SERVICE_DOMAIN}.demo_service")
            self.assertEqual(descriptor.runtime.module, "zaiwu.services.demo_service.server")
            self.assertEqual(descriptor.runtime.required_config_key, "enabled")
            self.assertEqual(descriptor.runtime.default_internal_port, 19555)
            self.assertIn("discovered", descriptor.tags)

    def test_reconcile_autostarts_configured_service(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_root = Path(temp_dir) / "runs"
            counter_file = Path(temp_dir) / "counter.txt"
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [services.fixture_worker]
                    enabled = true
                    autostart = true
                    start_args = ["--counter-file", "{counter_file}"]
                    """
                ),
                encoding="utf-8",
            )

            registry = ServiceRegistry(
                [
                    ServiceDescriptor(
                        service_id=f"{DEFAULT_SERVICE_DOMAIN}.fixture_worker",
                        domain=DEFAULT_SERVICE_DOMAIN,
                        owner="tests",
                        version="0.1.0",
                        summary="Fixture worker",
                        exposes=["mcp"],
                        resource_profile=ResourceProfile(),
                        runtime=ServiceRuntimeSpec(
                            module="tests.fixtures.supervised_worker",
                            required_config_key="enabled",
                            default_internal_port=19610,
                        ),
                    )
                ]
            )

            result = reconcile_services(
                registry=registry,
                config_path=str(config_path),
                run_root=str(run_root),
                run_group="autostart",
            )
            self.assertIn(f"{DEFAULT_SERVICE_DOMAIN}.fixture_worker", result["desired"])
            self.assertIn(f"{DEFAULT_SERVICE_DOMAIN}.fixture_worker", result["started"])

            state_path = run_root / "autostart"
            deadline = time.time() + 8
            while time.time() < deadline:
                state = load_supervisor_state(str(state_path), "fixture_worker")
                if state is not None and state.get("worker_alive"):
                    self.assertTrue(counter_file.exists())
                    self.assertGreaterEqual(int(counter_file.read_text(encoding="utf-8").strip()), 1)
                    break
                time.sleep(0.1)
            else:
                self.fail("Timed out waiting for autostarted service to become alive")

            stop_supervised_worker(str(run_root), "autostart", "fixture_worker")

    def test_reconcile_defaults_to_manual_start(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_root = Path(temp_dir) / "runs"
            counter_file = Path(temp_dir) / "counter.txt"
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [services.fixture_worker]
                    enabled = true
                    start_args = ["--counter-file", "{counter_file}"]
                    """
                ),
                encoding="utf-8",
            )

            registry = ServiceRegistry(
                [
                    ServiceDescriptor(
                        service_id=f"{DEFAULT_SERVICE_DOMAIN}.fixture_worker",
                        domain=DEFAULT_SERVICE_DOMAIN,
                        owner="tests",
                        version="0.1.0",
                        summary="Fixture worker",
                        exposes=["mcp"],
                        resource_profile=ResourceProfile(),
                        runtime=ServiceRuntimeSpec(
                            module="tests.fixtures.supervised_worker",
                            required_config_key="enabled",
                            default_internal_port=19612,
                        ),
                    )
                ]
            )

            result = reconcile_services(
                registry=registry,
                config_path=str(config_path),
                run_root=str(run_root),
                run_group="manual-default",
            )
            self.assertEqual(result["desired"], [])
            self.assertEqual(result["started"], [])
            self.assertFalse(counter_file.exists())

    def test_reconcile_uses_default_model_root_for_required_assets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_root = Path(temp_dir) / "runs"
            counter_file = Path(temp_dir) / "counter.txt"
            models_root = Path(temp_dir) / "models"
            default_checkpoint = models_root / "streamsplat" / "streamsplat.safetensors"
            default_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            default_checkpoint.write_bytes(b"fixture")

            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [models.global]
                    root = "{models_root}"

                    [services.streamsplat]
                    autostart = true
                    start_args = ["--counter-file", "{counter_file}"]
                    """
                ),
                encoding="utf-8",
            )

            registry = ServiceRegistry(
                [
                    ServiceDescriptor(
                        service_id=f"{DEFAULT_SERVICE_DOMAIN}.streamsplat",
                        domain=DEFAULT_SERVICE_DOMAIN,
                        owner="tests",
                        version="0.1.0",
                        summary="Fixture worker with inferred checkpoint path",
                        exposes=["mcp"],
                        resource_profile=ResourceProfile(),
                        runtime=ServiceRuntimeSpec(
                            module="tests.fixtures.supervised_worker",
                            required_config_key="checkpoint_path",
                            default_internal_port=19611,
                        ),
                    )
                ]
            )

            result = reconcile_services(
                registry=registry,
                config_path=str(config_path),
                run_root=str(run_root),
                run_group="autostart-defaults",
            )
            self.assertIn(f"{DEFAULT_SERVICE_DOMAIN}.streamsplat", result["desired"])
            self.assertIn(f"{DEFAULT_SERVICE_DOMAIN}.streamsplat", result["started"])

            state_path = run_root / "autostart-defaults"
            deadline = time.time() + 8
            while time.time() < deadline:
                state = load_supervisor_state(str(state_path), "streamsplat")
                if state is not None and state.get("worker_alive"):
                    self.assertTrue(counter_file.exists())
                    break
                time.sleep(0.1)
            else:
                self.fail("Timed out waiting for inferred-default service to autostart")

            stop_supervised_worker(str(run_root), "autostart-defaults", "streamsplat")


if __name__ == "__main__":
    unittest.main()
