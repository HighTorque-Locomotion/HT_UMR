import sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from source_feature_storage import save_cache, load_cache, remove_cache


class CacheStorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.payload = {
            "slots": np.arange(120, dtype=np.float32).reshape(10, 4, 3),
            "ids": np.arange(10, dtype=np.int32),
            "name": np.asarray("dance"),
            "empty": np.zeros((10, 0, 2), dtype=np.int32),
        }

    def test_mmap_exact_readonly_chunks(self):
        path = self.root / "motion.npycache"
        save_cache(path, self.payload)
        actual = load_cache(path)
        for key, value in self.payload.items():
            np.testing.assert_array_equal(actual[key], value)
            self.assertEqual(actual[key].dtype, value.dtype)
        self.assertIsInstance(actual["slots"], np.memmap)
        self.assertFalse(actual["slots"].flags.writeable)
        np.testing.assert_array_equal(
            actual["slots"][[9, 2, 0]], self.payload["slots"][[9, 2, 0]]
        )

    def test_legacy_npz(self):
        path = self.root / "motion.npz"
        save_cache(path, self.payload)
        for key, value in self.payload.items():
            np.testing.assert_array_equal(load_cache(path)[key], value)
        save_cache(path, self.payload)

    def test_legacy_cache_filename_without_npz_suffix(self):
        path = self.root / "feature_cache"
        save_cache(path, self.payload)
        np.testing.assert_array_equal(load_cache(path)["slots"], self.payload["slots"])

    def test_failed_write_not_published(self):
        path = self.root / "bad.npycache"
        with patch("source_feature_storage.np.save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_cache(path, self.payload)
        self.assertFalse(path.exists())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_object_arrays_rejected(self):
        for suffix in ["npz", "npycache"]:
            path = self.root / ("bad." + suffix)
            with self.assertRaises(ValueError):
                save_cache(path, {"object": np.array([{}], dtype=object)})
            self.assertFalse(path.exists())

    def test_no_overwrite_mmap_directory(self):
        path = self.root / "motion.npycache"
        save_cache(path, self.payload)
        with self.assertRaises(FileExistsError):
            save_cache(path, self.payload)
        np.testing.assert_array_equal(load_cache(path)["slots"], self.payload["slots"])

    def test_manifest_cannot_reference_external_files(self):
        import json

        path = self.root / "motion.npycache"
        save_cache(path, self.payload)
        manifest = json.loads((path / "manifest.json").read_text())
        manifest["arrays"]["slots"] = "../outside.npy"
        (path / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            load_cache(path)

    def test_cleanup_both_formats(self):
        for suffix in ["npz", "npycache"]:
            path = self.root / ("motion." + suffix)
            save_cache(path, self.payload)
            remove_cache(path)
            self.assertFalse(path.exists())
            remove_cache(path)


class RetargetCacheConsumerTests(unittest.TestCase):
    def test_actual_loader_and_self_contact_chunks_match(self):
        from types import SimpleNamespace
        import retarget_smpl_to_humanoid_surface_vector_batch as rt

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(data=root / "motion.npz", slots=root / "slots.npz")
            payload = dict(
                version=np.array([rt.SOURCE_FEATURE_CACHE_VERSION]),
                source_data=np.asarray(str(args.data.resolve())),
                source_sequence_key=np.asarray("dance"),
                template_name=np.asarray("human"),
                slots_path=np.asarray(str(args.slots.resolve())),
                frame_ids=np.array([10, 12, 14], dtype=np.int32),
                smpl_scale=np.array([0.5], dtype=np.float32),
                source_slot_part_ids=np.array([0, 1]),
                selected_slot_ids=np.array([1]),
                self_contact_pair_ids=np.array(
                    [[[0, 1]], [[1, 0]], [[0, 1]]], dtype=np.int32
                ),
                self_contact_distances=np.array(
                    [[0.1], [0.2], [0.3]], dtype=np.float32
                ),
                self_contact_weights=np.ones((3, 1), dtype=np.float32),
                self_contact_counts=np.ones(3, dtype=np.int32),
            )
            results = []
            for suffix in ["npz", "npycache"]:
                path = root / ("cache." + suffix)
                save_cache(path, payload)
                kw = dict(
                    args=args,
                    seq_key="dance",
                    frame_ids=payload["frame_ids"],
                    template_cfg={"name": "human"},
                    smpl_scale=0.5,
                    source_slot_part_ids=payload["source_slot_part_ids"],
                    selected_slot_ids=payload["selected_slot_ids"],
                )
                cache = rt.load_source_feature_cache(path, **kw)
                results.append(rt.source_cache_self_contact_maps(cache, [2, 0]))
                with self.assertRaises(ValueError):
                    rt.load_source_feature_cache(
                        path, **{**kw, "frame_ids": np.array([0, 1, 2])}
                    )
            for left, right in zip(*results):
                for key in left:
                    np.testing.assert_array_equal(left[key], right[key])


class BatchNamingTests(unittest.TestCase):
    def test_colliding_motion_names_rejected_before_dispatch(self):
        from humanoid_retarget_pipeline_batch import validate_unique_outputs

        with self.assertRaisesRegex(ValueError, "output collision"):
            validate_unique_outputs(
                [
                    {"out_path": "same.npz", "motion_file": "a/b.npz"},
                    {"out_path": "same.npz", "motion_file": "a__b.npz"},
                ]
            )
        validate_unique_outputs(
            [
                {"out_path": "first.npz", "motion_file": "a.npz"},
                {"out_path": "second.npz", "motion_file": "b.npz"},
            ]
        )


class BatchCacheLifecycleTests(unittest.TestCase):
    def test_child_success_cleans_cache_and_failure_preserves_it(self):
        import contextlib, io, threading
        from humanoid_retarget_pipeline_batch import run_one

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suffix in ["npz", "npycache"]:
                for code in [0, 1]:
                    cache = root / f"job{code}.{suffix}"
                    save_cache(cache, {"values": np.arange(10)})
                    task = dict(
                        worker=0,
                        index=1,
                        total=1,
                        motion_file=root / "input.npz",
                        out_path=root / "out.npz",
                        temp_config_path=root / "config.json",
                        cmd=[sys.executable, "-c", f"raise SystemExit({code})"],
                        dry_run=False,
                        compact_log=True,
                        tail_lines_on_error=5,
                        source_feature_cache=cache,
                    )
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = run_one(task, threading.Lock())
                    self.assertEqual(result["status"], "ok" if code == 0 else "failed")
                    self.assertEqual(cache.exists(), code != 0)
