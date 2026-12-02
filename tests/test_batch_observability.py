import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from batch_observability import last_report, profile_run, timed, write_result


class ObservabilityTests(unittest.TestCase):
    def test_reports_success_and_failure_without_changing_return(self):
        @timed("inner")
        def inner(x):
            if x < 0:
                raise ValueError("bad")
            return x + 1

        @profile_run
        def run(x):
            return inner(x)

        with (
            patch.dict(os.environ, {"UMR_BATCH_PROFILE": "1"}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(run(2), 3)
            self.assertEqual(last_report()["status"], "ok")
            self.assertIn("inner", last_report()["stages"])
            with self.assertRaises(ValueError):
                run(-1)
            self.assertEqual(last_report()["status"], "failed")

    def test_atomic_output_retains_previous_on_write_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "result.npz"
            payload = {
                "qpos": np.zeros((3, 7)),
                "frame_ids": np.arange(3),
                "fps": np.array([30]),
            }
            write_result(p, payload)
            before = p.read_bytes()
            with (
                patch(
                    "batch_observability.np.savez_compressed",
                    side_effect=OSError("disk full"),
                ),
                self.assertRaises(OSError),
            ):
                write_result(p, payload)
            self.assertEqual(p.read_bytes(), before)
            self.assertEqual(list(Path(tmp).iterdir()), [p])

    def test_writer_preserves_npz_suffix_and_existing_permissions(self):
        import stat

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "result"
            data = {"qpos": np.zeros((1, 7)), "frame_ids": np.array([0])}
            write_result(p, data)
            published = p.with_suffix(".npz")
            self.assertTrue(published.exists())
            published.chmod(0o640)
            write_result(p, data)
            self.assertEqual(stat.S_IMODE(published.stat().st_mode), 0o640)

    def test_stored_and_compressed_payloads_are_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = {
                "qpos": np.arange(21, dtype=np.float64).reshape(3, 7),
                "frame_ids": np.arange(3),
                "joint_names": np.array(["root"], dtype=object),
            }
            for mode in ["stored", "compressed"]:
                write_result(Path(tmp) / mode, data, mode)
            with (
                np.load(Path(tmp) / "stored.npz", allow_pickle=True) as a,
                np.load(Path(tmp) / "compressed.npz", allow_pickle=True) as b,
            ):
                for key in data:
                    np.testing.assert_array_equal(a[key], b[key])
