import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
rng=np.random.default_rng(628);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for n in [24,25,100,1000]:
  for mode in range(3):
   vertices=rng.normal(size=(n,3)).astype(np.float32);faces=rng.integers(0,n,size=(n*2,3),dtype=np.int32);points=rng.normal(size=(30,3)).astype(np.float32)
   if mode==1:vertices=np.round(vertices)
   if mode==2:points[:10]=vertices[:10]
   expected=common.bind_points_to_mesh(points,vertices,faces);np.savez(p/'in.npz',points=points,vertices=vertices,faces=faces);subprocess.run([sys.argv[1],str(p/'in.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    for key,value in expected.items():assert value.shape==actual[key].shape and value.tobytes()==actual[key].tobytes(),(n,mode,key,np.max(np.abs(value-actual[key])))
   count+=1
print(json.dumps(dict(exact=True,cases=count)))
