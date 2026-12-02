import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2]);import smpl_surface_retarget_common as common
count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for dtype in ['<f2','<f4','>f4','<f8','>f8','i1','<i2','>i2','<i4','>i4','<i8','>i8','u1','<u2','>u2','<u4','>u4','<u8','>u8','?','O']:
  for fortran in [False,True]:
   data=np.arange(5*66).reshape(5,66).astype(dtype)
   if fortran:data=np.asfortranarray(data)
   np.savez(p/'in.npz',poses=data,trans=np.zeros((5,3)),betas=np.zeros(10))
   expected=common.load_smplx_npz_motion(p/'in.npz');subprocess.run([sys.argv[1],str(p/'in.npz'),'-',str(p/'out.npz'),'cpu'],check=True)
   with np.load(p/'out.npz') as actual:
    for key in ['pose_aa','trans_orig','beta']:assert expected[key].tobytes()==actual[key].tobytes(),(dtype,fortran,key)
   count+=1
print(json.dumps(dict(exact=True,cases=count)))
