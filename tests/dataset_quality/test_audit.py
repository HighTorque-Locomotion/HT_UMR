import importlib.util,unittest
from pathlib import Path
import numpy as np,mujoco
S=Path(__file__).resolve().parents[2]/'scripts/dataset_quality/audit.py';spec=importlib.util.spec_from_file_location('audit',S);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
class AuditTests(unittest.TestCase):
 def setUp(self):
  self.m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1"/><body name="l_ankle_roll_link" pos="-.2 0 0"><joint/><geom type="sphere" size=".05"/></body><body name="r_ankle_roll_link" pos=".2 0 0"><joint/><geom type="sphere" size=".05"/></body></body></worldbody></mujoco>');self.q=np.tile(self.m.qpos0,(3,1));self.q[:,2]=1
 def test_quaternion_sign_is_not_root_jump(self):
  self.q[1,3:7]*=-1;r=a.measure(self.m,self.q,120);self.assertAlmostEqual(r['root_step_max_deg'],0)
 def test_reject_nonfinite(self):
  self.q[1,0]=np.nan
  with self.assertRaises(ValueError):a.check_arrays(self.q,120,np.arange(3),self.m)
 def test_reject_missing_frame(self):
  with self.assertRaises(ValueError):a.check_arrays(self.q,120,np.array([0,2,3]),self.m)
 def test_ground_is_detected(self):
  self.q[:,2]=-.1;r=a.measure(self.m,self.q,120);self.assertGreater(r['ground_max_mm'],100);self.assertFalse(r['ground_gate_pass'])
 def test_events_preserve_true_count(self):
  r=a.spans(np.array([True,False,True,False,True]),limit=2);self.assertEqual(r['range_count'],3);self.assertTrue(r['truncated']);self.assertEqual(r['ranges'],[[0,0],[2,2]])
if __name__=='__main__':unittest.main()
