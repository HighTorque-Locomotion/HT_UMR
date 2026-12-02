import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
binary,scripts,usd,*motions=sys.argv[1:];sys.path.insert(0,scripts)
import soma_source
with tempfile.TemporaryDirectory() as t:
 for motion in motions:
  sequence=soma_source.load_soma_bvh_motion(motion,usd);frames=np.arange(sequence['num_frames'],dtype=np.int32)
  subprocess.run([binary,motion,usd,str(Path(t)/'out.npz')],check=True)
  with np.load(Path(t)/'out.npz') as actual:
   axis=Rotation.from_euler('x',sequence['motion_values'].astype(np.float64).reshape(-1,1),degrees=True).as_matrix();assert axis.tobytes()==actual['axis_x'].tobytes(),('single_axis',motion)
   for key,zero in [('normal',False),('zero_fingers',True)]:
    ref=soma_source.soma_bvh_global_transforms(sequence,frames,zero);a=actual[key];assert ref.shape==a.shape and ref.dtype==a.dtype and ref.tobytes()==a.tobytes(),(motion,key,np.max(abs(ref-a)),int(np.count_nonzero(ref!=a)))
print(json.dumps(dict(exact=True,cases=len(motions)*2)))
