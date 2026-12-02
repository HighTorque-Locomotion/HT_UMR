import sys,tempfile,subprocess,json,joblib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,sys.argv[2]+'/scripts')
from prepare_grail_object_mjcf import write_motion
rng=np.random.default_rng(83)
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for case in range(4):
  pos=rng.normal(size=(37,3));rot=Rotation.random(37,random_state=rng).as_matrix()
  if case==1:pos=pos.astype(np.float32);rot=rot.astype(np.float32)
  if case==2:pos[0]=[1e16,1e-5,100000.];pos[1]=[-0.,1e-4,1e-308]
  if case==3:rot=rot[:30];rot+=rng.normal(size=rot.shape)*1e-4
  obj=dict(obj_t=pos,obj_R=rot,obj_scale=[1.3,.7,.01]);joblib.dump(dict(obj_data=obj),p/'input.pkl',compress=3)
  expected=write_motion(p/'reference.csv',obj)
  actual=int(subprocess.check_output([sys.argv[1],str(p/'input.pkl'),str(p/'native.csv')],text=True).strip())
  assert actual==expected and (p/'reference.csv').read_bytes()==(p/'native.csv').read_bytes(),(case,(p/'reference.csv').read_text(),(p/'native.csv').read_text())
  print(json.dumps(dict(exact=True,case=case,frames=actual)),flush=True)
