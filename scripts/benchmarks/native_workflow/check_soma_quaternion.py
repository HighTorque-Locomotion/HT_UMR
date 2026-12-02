"""SOMA quaternion and bind alignment oracle, including half turns and zero quaternions."""
import numpy as np,torch,sys,tempfile,subprocess,json
from pathlib import Path
from scipy.spatial.transform import Rotation
from soma.geometry.transforms import matrix_to_quaternion_xyzw,matrix_to_euler_xyz,quaternion_normalize_xyzw,quaternion_conjugate_xyzw,quaternion_multiply_xyzw,quaternion_twist_angle_xyzw,single_axis_rotation_matrices
from soma.procedural_transforms import _bind_alignment_quaternions
binary=sys.argv[1];torch.set_num_threads(1);rng=np.random.default_rng(473)
r=Rotation.from_rotvec(rng.normal(size=(22,3))).as_matrix().astype(np.float32);r[:4]=Rotation.from_rotvec(np.pi*np.r_[np.zeros((1,3)),np.eye(3)]).as_matrix()
q=rng.normal(size=(2,11,4)).astype(np.float32);q[0,0]=0;p=rng.normal(size=q.shape).astype(np.float32);angles=rng.normal(size=(2,11)).astype(np.float32);signs=np.where(np.arange(11)%2,-1,1).astype(np.float32);axis=(np.arange(11)%3).astype(np.int64)
bind=np.repeat(np.eye(4,dtype=np.float32)[None],22,0);bind[:,:3,:3]=r;bind[:,:3,3]=rng.normal(size=(22,3));starts=np.arange(11,dtype=np.int64);ends=starts+11
inputs=dict(rotations=r.reshape(2,11,3,3),q=q,p=p,angles=angles,signs=signs,axis=axis,bind=bind,starts=starts,ends=ends)
with tempfile.TemporaryDirectory() as temp:
 path=Path(temp);np.savez(path/'in.npz',**inputs)
 for device in ['cpu','cuda:0']:
  a={k:torch.from_numpy(v).to(device) for k,v in inputs.items()}
  expected=dict(quaternion=matrix_to_quaternion_xyzw(a['rotations']),euler=matrix_to_euler_xyz(a['rotations']),normalize=quaternion_normalize_xyzw(a['q']),conjugate=quaternion_conjugate_xyzw(a['q']),multiply=quaternion_multiply_xyzw(a['q'],a['p']),twist=quaternion_twist_angle_xyzw(a['q'],a['axis']),alignment=_bind_alignment_quaternions(a['bind'],a['starts'],a['ends']))
  expected.update({f'axis{i}':single_axis_rotation_matrices(a['angles'],i,a['signs']) for i in range(3)})
  subprocess.run([binary,device,str(path/'in.npz'),str(path/'out.npz')],check=True)
  with np.load(path/'out.npz') as actual:
   for k,v in expected.items():
    x=v.cpu().numpy();y=actual[k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(device,k,np.max(abs(x-y)),np.count_nonzero(x!=y))
print(json.dumps(dict(exact=True,cases=2,fields=10)))
