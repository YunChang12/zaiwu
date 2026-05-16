import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zaiwu.platform.config import load_layered_config, models_root_path


class PlatformConfigTests(unittest.TestCase):
    def _write_config(self, content: str) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as handle:
            handle.write(textwrap.dedent(content))
            return handle.name

    def test_layered_config_merges_global_domain_service_and_environment(self) -> None:
        config_path = self._write_config(
            """
            [global]
            storage_dir = "/tmp/global"

            [services.global]
            max_upload_mb = 500

            [services.depth_anything3]
            device = "cuda"

            [environments.dev.global]
            storage_dir = "/tmp/dev"

            [environments.dev.services.depth_anything3]
            device = "cpu"
            """
        )

        cfg = load_layered_config(config_path, domain="services", service="depth_anything3", environment="dev")
        self.assertEqual(cfg["storage_dir"], "/tmp/dev")
        self.assertEqual(cfg["max_upload_mb"], 500)
        self.assertEqual(cfg["device"], "cpu")

    def test_models_root_supports_environment_overrides(self) -> None:
        config_path = self._write_config(
            """
            [models.global]
            root = "/srv/zaiwu/models"

            [environments.prod.models.global]
            root = "/mnt/zaiwu/models"
            """
        )

        self.assertEqual(str(models_root_path(config_path)), "/srv/zaiwu/models")
        self.assertEqual(str(models_root_path(config_path, environment="prod")), "/mnt/zaiwu/models")


if __name__ == "__main__":
    unittest.main()
