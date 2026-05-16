import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zaiwu.services.common.config import load_config, load_service_config


class ConfigLoaderTests(unittest.TestCase):
    def _write_config(self, content: str) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as handle:
            handle.write(textwrap.dedent(content))
            return handle.name

    def test_supports_namespaced_tables(self) -> None:
        config_path = self._write_config(
            """
            [services.global]
            storage_dir = "/tmp/zaiwu/files"
            max_upload_mb = 256

            [services.depth_anything3]
            device = "cuda"
            model = "depth-anything/DA3MONO-LARGE"
            """
        )

        cfg = load_service_config(config_path, "depth_anything3")
        self.assertEqual(cfg["storage_dir"], "/tmp/zaiwu/files")
        self.assertEqual(cfg["max_upload_mb"], 256)
        self.assertEqual(cfg["device"], "cuda")
        self.assertEqual(cfg["model"], "depth-anything/DA3MONO-LARGE")

    def test_namespaced_values_override_legacy_flat_tables(self) -> None:
        config_path = self._write_config(
            """
            [global]
            storage_dir = "/tmp/legacy"
            max_upload_mb = 64

            [services.global]
            storage_dir = "/tmp/namespaced"

            [depth_anything3]
            device = "cpu"

            [services.depth_anything3]
            device = "cuda"
            """
        )

        cfg = load_service_config(config_path, "depth_anything3")
        self.assertEqual(cfg["storage_dir"], "/tmp/namespaced")
        self.assertEqual(cfg["max_upload_mb"], 64)
        self.assertEqual(cfg["device"], "cuda")

    def test_load_config_returns_empty_dict_for_missing_section(self) -> None:
        config_path = self._write_config("[services.unified]\nport = 8080\n")
        self.assertEqual(load_config(config_path, "depth_anything3"), {})

if __name__ == "__main__":
    unittest.main()
