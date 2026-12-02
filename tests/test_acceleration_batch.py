import sys, unittest
from pathlib import Path
import numpy as np, mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from umr_acceleration import kinematics as accelerated

from umr_acceleration.native import build_available


@unittest.skipUnless(build_available(), "Build the optional native backend first")
class BatchTests(unittest.TestCase):
    def test_random_poses_match_native_mj_jac(self):
        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".1"/><body pos="0 0 .3"><joint axis="0 1 0"/><geom size=".1"/></body></body></worldbody></mujoco>'
        )
        d = mujoco.MjData(m)
        rng = np.random.default_rng(18)
        for _ in range(20):
            q = d.qpos.copy()
            mujoco.mj_integratePos(m, q, rng.normal(size=m.nv), 0.2)
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            points = np.ascontiguousarray(rng.normal(size=(12, 3)))
            normals = rng.normal(size=(12, 3))
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            bodies = np.array([1, 2] * 6, dtype=np.int32)
            jp, jr, jn = accelerated.batch(m, d, bodies, points, normals)
            for i in range(12):
                p = np.zeros((3, m.nv))
                r = np.zeros_like(p)
                mujoco.mj_jac(m, d, p, r, points[i], int(bodies[i]))
                np.testing.assert_array_equal(jp[i], p)
                np.testing.assert_array_equal(jr[i], r)
                n = normals[i]
                skew = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
                np.testing.assert_allclose(jn[i], -skew @ r, rtol=0, atol=5e-16)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(build_available(), "Build the optional native backend first")
class PiPlusBatchTests(unittest.TestCase):
    def test_real_piplus_calibrated_slots_and_28_dof_jacobians(self):
        from types import SimpleNamespace
        import smpl_surface_retarget_common as common

        root = Path(__file__).resolve().parents[1]
        m = mujoco.MjModel.from_xml_path(
            str(root / "assets/piplus_40v_0908/piplus_40v_260908_no_hyperextension.xml")
        )
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.assertEqual(m.nv, 28)
        rng = np.random.default_rng(42)
        n = 64
        template = dict(
            geom_ids=rng.integers(0, m.ngeom, n, dtype=np.int32),
            local_pos=rng.normal(size=(n, 3)).astype(np.float32),
            local_normals=rng.normal(size=(n, 3)).astype(np.float32),
        )
        # Local-region binding replaces selected coordinates before solving.
        template["local_pos"][::3] *= 0.2
        template["local_normals"][::3] = [0, 0, 1]
        ref = common.TemplateSlotKinematicsCache(m, d, template)
        ns = SimpleNamespace(**common.__dict__)
        accelerated.install(ns)
        cache = ns.TemplateSlotKinematicsCache(m, d, template)
        ids = np.array([0, 13, 7, 13, 33, 51])
        cache.ensure(ids)
        np.testing.assert_allclose(
            cache.points(ids), ref.points(ids), atol=2e-15, rtol=0
        )
        for i in ids:
            np.testing.assert_allclose(
                cache.point_jacobian(i), ref.point_jacobian(i), atol=3e-15, rtol=0
            )
            np.testing.assert_allclose(
                cache.normal_jacobian(i), ref.normal_jacobian(i), atol=3e-15, rtol=0
            )
