import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zaiwu.platform.config import DEFAULT_SERVICE_DOMAIN
from zaiwu.platform.registry import build_default_registry


class RegistryContractTests(unittest.TestCase):
    def test_service_catalog_is_populated(self) -> None:
        registry = build_default_registry()
        services = registry.list_services(domain=DEFAULT_SERVICE_DOMAIN)
        self.assertGreaterEqual(len(services), 10)

    def test_every_service_has_required_contract_fields(self) -> None:
        registry = build_default_registry()
        for descriptor in registry.list_services():
            self.assertTrue(descriptor.service_id)
            self.assertTrue(descriptor.owner)
            self.assertTrue(descriptor.summary)
            self.assertTrue(descriptor.exposes)
            self.assertTrue(descriptor.health_checks)
            self.assertTrue(descriptor.config_schema)
            self.assertIsNotNone(descriptor.runtime)
            self.assertTrue(descriptor.runtime.module)

    def test_all_service_job_capabilities_are_marked_async(self) -> None:
        registry = build_default_registry()
        for descriptor in registry.list_services(domain=DEFAULT_SERVICE_DOMAIN):
            for capability in descriptor.job_capabilities:
                self.assertTrue(
                    capability.async_supported,
                    msg=f"{descriptor.service_id}.{capability.name} should be async-supported",
                )


if __name__ == "__main__":
    unittest.main()
