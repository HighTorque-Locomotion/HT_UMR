import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/local_regions"))
from flat_support import correct, support_weights


class SupportDetection(unittest.TestCase):
    def feet(self, frames):
        sole = np.array([[-0.05, -0.02, 0.0], [-0.05, 0.02, 0.0], [0.05, 0.0, 0.0]])
        return [np.tile(sole, (frames, 1, 1)) for _ in range(2)]

    def test_planted(self):
        for fps in (30, 60, 120):
            weights = support_weights(self.feet(fps), fps)
            np.testing.assert_array_equal(weights, np.ones(fps))

    def test_stationary_on_step(self):
        tracks = self.feet(60)
        tracks[0][:, :, 2] += 0.08
        self.assertFalse(support_weights(tracks, 60).any())

    def test_slow_pivot_about_toe(self):
        tracks = self.feet(60)
        toe = tracks[0][0, 2].copy()
        angle = np.linspace(0, 0.15, 60)
        for i, a in enumerate(angle):
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            tracks[0][i, :, :2] = (tracks[0][i, :, :2] - toe[:2]) @ rot.T + toe[:2]
        self.assertFalse(support_weights(tracks, 60).any())

    def test_raised_heel_and_transition(self):
        tracks = self.feet(90)
        tracks[1][30:60, :2, 2] = 0.025
        weights = support_weights(tracks, 30)
        self.assertTrue((weights[30:60] == 0).all())
        self.assertEqual(weights[0], 1)
        self.assertEqual(weights[-1], 1)
        self.assertLess(weights[27], weights[25])

    def test_short_support(self):
        self.assertFalse(support_weights(self.feet(6), 30).any())

    def test_packaged_robot_keeps_root_rotation_and_upper_body(self):
        xml = ROOT / "assets/piplus_40v_0908/piplus_40v_260908_no_hyperextension.xml"
        model = mujoco.MjModel.from_xml_path(str(xml))
        poses = np.tile(model.qpos0, (30, 1)).astype(np.float32)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        marker = model.body("l_foot_contact_rear_outer").id
        poses[:, 2] += 0.006 - data.xpos[marker, 2]
        poses[:, 0] += np.linspace(0, 0.003, len(poses))
        result, weights = correct(model, poses, self.feet(30), 30)
        np.testing.assert_array_equal(weights, np.ones(30))
        np.testing.assert_array_equal(result[:, 3:7], poses[:, 3:7])
        for j in range(model.njnt):
            name = model.joint(j).name or ""
            if any(part in name for part in ("head", "arm", "shoulder", "elbow")):
                col = model.jnt_qposadr[j]
                np.testing.assert_array_equal(result[:, col], poses[:, col])
        path = []
        for pose in result:
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            path.append(data.xpos[marker].copy())
        self.assertLess(np.ptp(path, axis=0)[0], 0.0001)
        self.assertLess(np.max(np.abs(np.array(path)[:, 2])), 0.001)


if __name__ == "__main__":
    unittest.main()
