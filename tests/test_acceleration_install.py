"""Integration boundaries: optional backends must not erase local-region hooks."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from umr_acceleration import enable
except ImportError:
    enable = None


class AccelerationInstallTests(unittest.TestCase):
    def test_native_backend_is_a_noop(self):
        self.assertIsNotNone(enable, "Acceleration integration is not implemented")
        marker = object()
        module = SimpleNamespace(main=marker, bind_robot_slots=marker)
        enable(module, "native")
        self.assertIs(module.main, marker)
        self.assertIs(module.bind_robot_slots, marker)

    def test_unknown_backend_fails_explicitly(self):
        self.assertIsNotNone(enable, "Acceleration integration is not implemented")
        with self.assertRaises(ValueError):
            enable(SimpleNamespace(), "typo")

    def test_cpp_preserves_binding_hooks_and_main(self):
        self.assertIsNotNone(enable, "Acceleration integration is not implemented")
        import umr_acceleration.native as native

        if not native.build_available():
            self.skipTest("Build C++ backend to run acceleration tests")
        spec = importlib.util.spec_from_file_location(
            "integration_rt",
            ROOT / "scripts/retarget_smpl_to_humanoid_surface_vector.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        common_before = dict(module.common.__dict__)
        import source_self_contact

        source_before = dict(source_self_contact.__dict__)
        aliases = [
            (m, m._compute_source_self_contact_map_groups)
            for name, m in list(sys.modules.items())
            if name.startswith("retarget_body_segment_")
            and hasattr(m, "_compute_source_self_contact_map_groups")
        ]
        try:
            marker = lambda *a, **kw: "local-region-binding"
            module.bind_robot_slots = marker
            module.bind_source_slots_with_normals = marker
            original_main = module.main
            enable(module, "cpp")
            self.assertIs(module.main, original_main)
            self.assertIs(module.bind_robot_slots, marker)
            self.assertIs(module.bind_source_slots_with_normals, marker)
            self.assertTrue(
                hasattr(module.common.TemplateSlotKinematicsCache, "surface_rows")
            )
            # Repeating the same installation is safe; changing modes in-process
            # must not silently mix native and accelerated state.
            frame = module.solve_frame_body_segment_qp
            enable(module, "cpp")
            self.assertIs(module.solve_frame_body_segment_qp, frame)
            with self.assertRaises(RuntimeError):
                enable(module, "native")
        finally:
            for m, fn in aliases:
                m._compute_source_self_contact_map_groups = fn
            module.common.__dict__.clear()
            module.common.__dict__.update(common_before)
            source_self_contact.__dict__.clear()
            source_self_contact.__dict__.update(source_before)


if __name__ == "__main__":
    unittest.main()
