import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from source_feature_storage import ChunkStore, chunk_view


class ChunkStoreTests(unittest.TestCase):
    def test_streamed_arrays_publish_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.npycache"
            with ChunkStore(path, 7) as store:
                x = np.arange(42, dtype=np.float32).reshape(7, 2, 3)
                for a, b in [(0, 3), (3, 6), (6, 7)]:
                    store.write("positions", a, b, x[a:b])
                self.assertFalse(path.exists())
                np.testing.assert_array_equal(store.array("positions"), x)
                store.array("positions")[:, :, 2] -= 0.25
                store.finish({"version": np.array([1]), "name": np.asarray("sample")})
            from source_feature_storage import load_cache

            x[:, :, 2] -= 0.25
            np.testing.assert_array_equal(load_cache(path)["positions"], x)

    def test_incomplete_or_exception_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.npycache"
            with self.assertRaises(ValueError), ChunkStore(p, 4) as s:
                s.write("x", 0, 2, np.zeros((2, 3)))
                s.finish({})
            self.assertFalse(p.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_forward_reverse_and_tail_match_advanced_index(self):
        a = np.arange(70).reshape(7, 10)
        for ids in [[0, 1, 2], [6, 5, 4], [6], [0], [2, 0, 5]]:
            b = chunk_view(a, ids)
            np.testing.assert_array_equal(b, a[ids])
            if len(ids) == 1 or abs(ids[1] - ids[0]) == 1:
                self.assertTrue(np.shares_memory(a, b))

    def test_empty(self):
        a = np.zeros((3, 2))
        self.assertEqual(chunk_view(a, []).shape, (0, 2))

    def test_orphan_staging_cleanup_is_task_specific(self):
        from source_feature_storage import remove_cache

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            own = root / ".job.run1.npycache.abcd"
            other = root / ".job.run2.npycache.abcd"
            own.mkdir()
            other.mkdir()
            (own / "chunk.npy").write_bytes(b"partial")
            remove_cache(root / "job.run1.npycache", include_temporary=True)
            self.assertFalse(own.exists())
            self.assertTrue(other.exists())

    def test_npz_and_npy_names_are_unique_across_runs(self):
        from source_feature_storage import task_cache_path

        for kind in ["npz", "npy"]:
            one = task_cache_path(Path("/cache"), "clip", "g1", "run1", 2, kind)
            two = task_cache_path(Path("/cache"), "clip", "g1", "run2", 2, kind)
            self.assertNotEqual(one, two)
            self.assertIn("run1.2", one.name)
