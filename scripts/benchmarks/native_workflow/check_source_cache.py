import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
from retarget_body_segment_surface import normalize_vectors
rng=np.random.default_rng(831)
left=rng.normal(size=(1000,3)).astype(np.float32);right=rng.normal(size=(1000,3)).astype(np.float32);left[0]=right[0];left[1]=0;right[1]=[1e-9,0,0]
reference=rng.normal(size=(512,3)).astype(np.float32);ids=rng.choice(512,256,replace=False).astype(np.int32);source=rng.normal(size=(512,3));rotations=rng.normal(size=(256,3,3)).astype(np.float32)
smpl=[];soma=[]
for l,r in zip(left,right):
 joints=np.zeros((4,3),np.float32);joints[common.SMPLX_JOINT_IDS['L_Hip']]=l;joints[common.SMPLX_JOINT_IDS['R_Hip']]=r
 smpl.append(common.qpos_body_heading(joints));soma.append(common.source_qpos_body_heading(np.array([l,r]),['LeftLeg','RightLeg']))
expected_normals=source.copy();expected_normals[ids]=normalize_vectors(np.einsum('sij,sj->si',rotations,normalize_vectors(reference[ids]))).astype(np.float32)
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);np.savez(p/'in.npz',left=left,right=right,reference=reference,ids=ids,source=source,rotations=rotations);subprocess.run([sys.argv[1],str(p/'in.npz'),str(p/'out.npz')],check=True)
 with np.load(p/'out.npz') as actual:
  for key,value in dict(smpl=np.array(smpl),soma=np.array(soma),normals=expected_normals).items():assert value.tobytes()==actual[key].tobytes(),(key,np.max(np.abs(value-actual[key])))
print(json.dumps(dict(exact=True,heading_cases=2000,transport_slots=256)))
