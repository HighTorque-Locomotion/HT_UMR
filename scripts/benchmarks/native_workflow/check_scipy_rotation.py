import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
rng=np.random.default_rng(340)
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for case in range(4):
  matrices=Rotation.random(37,random_state=rng).as_matrix()
  if case==1:matrices=matrices.astype(np.float32).astype(np.float64)
  if case==2:matrices+=rng.normal(size=matrices.shape)*.0001
  if case==3:matrices*=2.
  expected=Rotation.from_matrix(matrices).as_quat()[:,[3,0,1,2]]
  np.savez(p/'in.npz',matrix=matrices);subprocess.run([sys.argv[1],str(p/'in.npz'),str(p/'out.npz')],check=True)
  with np.load(p/'out.npz') as data:
   actual=data['quaternions'];assert expected.tobytes()==actual.tobytes(),(case,np.max(abs(expected-actual)))
  print(json.dumps(dict(exact=True,case=case,matrices=37)),flush=True)
