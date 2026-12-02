import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from umr_acceleration import source as source_fast

from umr_acceleration.native import build_available


@unittest.skipUnless(build_available(), "Build the optional native backend first")
class DistanceTests(unittest.TestCase):
    def test_exact_float32_pair_distances(self):
        rng = np.random.default_rng(39)
        for scale in [0.001, 1.0, 1000.0]:
            p = (rng.normal(size=(456, 3)) * scale).astype(np.float32)
            i = rng.integers(0, 456, 83000)
            j = rng.integers(0, 456, 83000)
            expected = np.linalg.norm(p[i] - p[j], axis=1).astype(np.float32)
            np.testing.assert_array_equal(source_fast.pair_distances(p, i, j), expected)


if __name__ == "__main__":
    unittest.main()
