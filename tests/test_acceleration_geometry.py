import unittest, sys
from pathlib import Path
import numpy as np, mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from umr_acceleration import kinematics as accelerated

from umr_acceleration.native import build_available


@unittest.skipUnless(build_available(), "Build the optional native backend first")
class GeometryTests(unittest.TestCase):
    def test_transforms_match_grouped_native_numpy(self):
        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".1"/><geom pos=".2 .3 .4" euler=".1 .2 .3" size=".1"/></body></worldbody></mujoco>'
        )
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        rng = np.random.default_rng(25)
        t = dict(
            geom_ids=rng.integers(0, 2, 4096, dtype=np.int32),
            local_pos=rng.normal(size=(4096, 3)).astype(np.float32),
            local_normals=rng.normal(size=(4096, 3)),
        )
        ids = rng.choice(4096, 456, replace=False)
        for normal in [False, True]:
            local = t["local_normals" if normal else "local_pos"][ids]
            geoms = t["geom_ids"][ids]
            expected = np.empty((len(ids), 3))
            for g in np.unique(geoms):
                mask = geoms == g
                expected[mask] = local[mask] @ d.geom_xmat[g].reshape(3, 3).T + (
                    0 if normal else d.geom_xpos[g]
                )
            np.testing.assert_allclose(
                accelerated.geometry(d, t, ids, normal), expected, rtol=0, atol=1e-15
            )


if __name__ == "__main__":
    unittest.main()
