"""The full benchmark must dispatch through production local-region hooks."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_acceleration as benchmark


class LocalEntryTests(unittest.TestCase):
    def test_dispatch_uses_instrumented_module_and_restores_process_state(self):
        module = SimpleNamespace()
        previous = sys.modules.get("retarget_smpl_to_humanoid_surface_vector")
        argv = sys.argv
        seen = {}

        def run(path, run_name):
            seen["module"] = sys.modules["retarget_smpl_to_humanoid_surface_vector"]
            seen["argv"] = sys.argv.copy()
            self.assertTrue(str(path).endswith("local_regions/retarget.py"))

        with patch.object(benchmark.runpy, "run_path", side_effect=run):
            benchmark.run_local_region_entry(
                module, "config.json", "prepared", "audit", "cpp", None
            )
        self.assertIs(seen["module"], module)
        self.assertIn("--prepared", seen["argv"])
        self.assertIn("cpp", seen["argv"])
        self.assertNotIn("--soma-assets", seen["argv"])
        self.assertIs(sys.argv, argv)
        self.assertIs(
            sys.modules.get("retarget_smpl_to_humanoid_surface_vector"), previous
        )

    def test_soma_assets_preserved_and_failure_restores_state(self):
        argv = sys.argv

        def fail(*a, **kw):
            self.assertIn("--soma-assets", sys.argv)
            self.assertIn("assets", sys.argv)
            raise RuntimeError("test")

        with patch.object(benchmark.runpy, "run_path", side_effect=fail):
            with self.assertRaises(RuntimeError):
                benchmark.run_local_region_entry(
                    SimpleNamespace(), "config", "prepared", "audit", "native", "assets"
                )
        self.assertIs(sys.argv, argv)
