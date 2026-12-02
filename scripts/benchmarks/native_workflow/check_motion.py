import sys,tempfile,subprocess,json,zipfile
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
torch.set_num_threads(1);rng=np.random.default_rng(418);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for variant in range(4):
  pose=rng.normal(size=(5,66))*.1;trans=rng.normal(size=(5,3));betas=rng.normal(size=6)*.1;fields=dict(gender=np.array('NEUTRAL'),output_up=np.array('Z'),fps=np.array(60.))
  if variant==0:fields.update(poses=pose.reshape(5,22,3),trans=trans,betas=betas)
  elif variant==1:fields.update(pose_aa=pose,trans_orig=trans,beta=betas)
  elif variant==2:fields.update(root_orient=pose[:,:3],pose_body=pose[:,3:])
  else:
   directory=p/'flat';directory.mkdir();
   for key,value in dict(poses=pose,transl=trans,betas=betas,gender=np.array('neutral'),mocap_framerate=np.array(60.)).items():np.save(directory/(key+'.npy'),value)
  path=directory if variant==3 else p/'motion.npz'
  if variant!=3:
   np.savez(path,**fields)
   with zipfile.ZipFile(path,"a") as archive:
    archive.writestr("README.txt",b"unused metadata")
    archive.writestr("unused_bad.npy",b"\x93NUMPYbad header")
  expected=common.load_flat_smplx_sequence(path) if variant==3 else common.load_smplx_npz_motion(path);subprocess.run([sys.argv[1],str(path),'-',str(p/'out.npz'),'cpu'],check=True)
  with np.load(p/'out.npz') as a:
   for key in ['pose_aa','trans_orig','beta']:assert a[key].tobytes()==expected[key].tobytes(),(variant,key)
  metadata=json.loads((p/'out.npz.json').read_text())
  for key,value in metadata.items():assert value==expected[key],(variant,key,value,expected[key])
  count+=1
 for device in ['cpu','cuda']:
  for scale_mode in ['off','local','world']:
   np.savez(p/'motion.npz',poses=pose,trans=trans,betas=betas,human_scale=np.array(1.3),human_scale_mode=np.array(scale_mode));motion=common.load_smplx_npz_motion(p/'motion.npz');vertices,joints,_=common.smplx_motion_vertices_joints(motion,np.array([0,2,4]),Path(sys.argv[3]),batch_size=3,device=device,smplx_batch_size=3)
   subprocess.run([sys.argv[1],str(p/'motion.npz'),str(Path(sys.argv[3])/'SMPLX_NEUTRAL.npz'),str(p/'out.npz'),device],check=True)
   with np.load(p/'out.npz') as actual:
    for key,value in dict(vertices=vertices,joints=joints).items():assert value.tobytes()==actual[key].tobytes(),(device,scale_mode,key,np.max(np.abs(value-actual[key])))
   count+=1
print(json.dumps(dict(exact=True,cases=count)))
