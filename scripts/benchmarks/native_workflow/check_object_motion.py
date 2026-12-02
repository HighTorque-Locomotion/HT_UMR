"""CSV quaternion/coordinate conversion parity, including clipping and failure."""
import csv,json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
binary,repo=sys.argv[1:];sys.path.insert(0,str(Path(repo)/'scripts'))
from retarget_smpl_to_humanoid_surface_vector import read_prop_motion
rng=np.random.default_rng(331)
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp);motion=rng.normal(size=(37,7));motion[0,3:]=[0,0,0,1];motion[1,3:]=[1,0,0,0]
 with (p/'prop.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['px','py','pz','qx','qy','qz','qw','label']);w.writerows([*row,'a,"b\nc'] for row in motion)
 frames=np.array([-5,0,1,4,20,36,99],dtype=np.int32);np.savez(p/'frames.npz',frames=frames);cases=[]
 for up,convert,ground in [('y',True,True),('Y',True,False),('z',True,True),('y',False,True),('z',False,False)]:
  expected=read_prop_motion(p/'prop.csv',frames,up,convert,ground,.123456789,-.03456789,.789123456)
  subprocess.run([binary,str(p/'prop.csv'),up,str(int(convert)),str(int(ground)),'.123456789','-.03456789','.789123456',str(p/'frames.npz'),str(p/'out.npz')],check=True)
  with np.load(p/'out.npz') as a:
   for k in ['positions','rot_mats','quats_wxyz','num_rows']:
    x=np.asarray(expected[k]);y=a[k];assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(up,convert,ground,k,float(np.max(abs(x-y))),int(np.count_nonzero(x!=y)))
  cases.append(dict(up=up,convert=convert,ground=ground))
 print(json.dumps(dict(exact=True,cases=cases)))
