import sys, unittest
from pathlib import Path
import numpy as np, mujoco

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "scripts"))
import smpl_surface_retarget_common as common
from umr_acceleration import kinematics as accelerated

from umr_acceleration.native import build_available


@unittest.skipUnless(build_available(), "Build the optional native backend first")
class SurfaceTests(unittest.TestCase):
    def test_surface_row_order_weights_and_zero_cost(self):
        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
        )
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        rng = np.random.default_rng(12)
        template = dict(
            geom_ids=np.zeros(16, dtype=np.int32),
            local_pos=rng.normal(size=(16, 3)),
            local_normals=rng.normal(size=(16, 3)),
        )
        original = common.TemplateSlotKinematicsCache
        ref = original(m, d, template)
        self.addCleanup(setattr, common, "TemplateSlotKinematicsCache", original)
        self.addCleanup(
            setattr, common, "template_points_world_z", common.template_points_world_z
        )
        accelerated.install(common)
        fast = common.TemplateSlotKinematicsCache(m, d, template)
        ids = np.array([12, 3, 6, 9, 2])
        source = rng.normal(size=(16, 3))
        norm = rng.normal(size=(16, 3))
        pc = np.arange(16) % 3
        nc = np.arange(16) % 4
        rows = []
        res = []
        for i in ids:
            if pc[i] > 0:
                rows.append(np.sqrt(pc[i]) * ref.point_jacobian(i))
                res.append(np.sqrt(pc[i]) * (ref.point(i) - source[i]))
        for i in ids:
            if nc[i] > 0:
                rows.append(np.sqrt(nc[i]) * ref.normal_jacobian(i))
                res.append(
                    np.sqrt(nc[i])
                    * (ref.normal(i) - norm[i] / max(np.linalg.norm(norm[i]), 1e-12))
                )
        r, s = fast.surface_rows(ids, source, norm, None, pc, nc)
        np.testing.assert_allclose(
            np.concatenate(r), np.concatenate(rows), atol=1e-15, rtol=0
        )
        np.testing.assert_allclose(
            np.concatenate(s), np.concatenate(res), atol=1e-15, rtol=0
        )
        common.TemplateSlotKinematicsCache = original


if __name__ == "__main__":
    unittest.main()


from umr_acceleration.native import build_available


@unittest.skipUnless(build_available(), "Build the optional native backend first")
class CacheOrderTests(unittest.TestCase):
    def test_point_then_normal_on_unbatched_slot(self):
        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
        )
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        original = common.TemplateSlotKinematicsCache
        self.addCleanup(setattr, common, "TemplateSlotKinematicsCache", original)
        self.addCleanup(
            setattr, common, "template_points_world_z", common.template_points_world_z
        )
        accelerated.install(common)
        t = dict(
            geom_ids=np.zeros(1, dtype=np.int32),
            local_pos=np.array([[0.1, 0.2, 0.3]]),
            local_normals=np.array([[0.0, 0.0, 1.0]]),
        )
        try:
            cache = common.TemplateSlotKinematicsCache(m, d, t)
            cache.point_jacobian(0)
            np.testing.assert_allclose(
                cache.normal_jacobian(0),
                original(m, d, t).normal_jacobian(0),
                atol=1e-15,
            )
        finally:
            common.TemplateSlotKinematicsCache = original


from umr_acceleration.native import build_available


@unittest.skipUnless(build_available(), "Build the optional native backend first")
class BatchGroundTests(unittest.TestCase):
    def test_z_rows_preserve_requested_order_and_repeated_ids(self):
        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
        )
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        original = common.TemplateSlotKinematicsCache
        self.addCleanup(setattr, common, "TemplateSlotKinematicsCache", original)
        self.addCleanup(
            setattr, common, "template_points_world_z", common.template_points_world_z
        )
        accelerated.install(common)
        t = dict(
            geom_ids=np.zeros(3, dtype=np.int32),
            local_pos=np.array([[0.1, 0.2, 0.3], [0.2, 0.4, 0.7], [-0.2, 0.5, -0.4]]),
            local_normals=np.tile([0.0, 0.0, 1.0], (3, 1)),
        )
        try:
            cache = common.TemplateSlotKinematicsCache(m, d, t)
            ref = original(m, d, t)
            ids = np.array([2, 0, 2, 1])
            expected = np.asarray([ref.point_jacobian(i)[2] for i in ids])
            np.testing.assert_array_equal(cache.point_z_jacobians(ids), expected)
        finally:
            common.TemplateSlotKinematicsCache = original
