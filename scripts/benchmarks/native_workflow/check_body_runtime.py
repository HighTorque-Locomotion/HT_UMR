import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
torch.set_num_threads(1);rng=np.random.default_rng(127);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for device in ['cpu','cuda']:
  for length in [1,3,15]:
   for requested in [0,4,7]:
    np.savez(p/'motion.npz',poses=(rng.normal(size=(length,66))*.15).astype(np.float32),trans=rng.normal(size=(length,3)).astype(np.float32),betas=rng.normal(size=10).astype(np.float32),human_scale=1.17,human_scale_mode='local')
    sequence=common.load_smplx_npz_motion(p/'motion.npz')
    vertices,joints,_=common.smplx_motion_vertices_joints(sequence,np.arange(length,dtype=np.int32),Path(sys.argv[3]),batch_size=4,device=device,smplx_batch_size=requested,smplx_batch_size_max=7)
    subprocess.run([sys.argv[1],str(p/'motion.npz'),sys.argv[3],str(p/'out.npz'),device,str(requested)],check=True)
    with np.load(p/'out.npz') as actual:
     for key,value in dict(vertices=vertices,joints=joints).items():assert value.tobytes()==actual[key].tobytes(),(device,length,requested,key,np.max(np.abs(value-actual[key])))
    count+=1
print(json.dumps(dict(exact=True,cases=count)))
