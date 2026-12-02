"""Dense BatchedSkinning FK/align/rebind/LBS operation parity."""
import json,sys,subprocess,tempfile
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from scipy.sparse import csc_matrix
from soma.io import load_rig_from_usd
from soma.geometry.batched_skinning import BatchedSkinning
binary,asset=sys.argv[1:];torch.set_num_threads(1);rng=np.random.default_rng(892);rig=load_rig_from_usd(asset,skin_mesh_name='c_skin_lo');weights=csc_matrix((rig['skinning_weights_data'],rig['skinning_weights_indices'],rig['skinning_weights_indptr']),shape=rig['skinning_weights_shape']).toarray()
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp);cases=[]
 for device in ['cpu','cuda:0']:
  for bind_batch,pose_batch in [(0,3),(1,3),(3,1),(3,3)]:
   bind=rig['bind_pose_world'].copy();shape=rig['bind_shape'].copy()
   if bind_batch:bind=np.repeat(bind[None],bind_batch,0);shape=np.repeat(shape[None],bind_batch,0)
   shape=shape+rng.normal(size=shape.shape).astype(np.float32)*.1
   rotations=Rotation.from_rotvec(rng.normal(size=(pose_batch*len(bind[0] if bind_batch else bind),3))*.1).as_matrix().astype(np.float32).reshape(pose_batch,-1,3,3)
   inputs=dict(parents=rig['joint_parent_ids'],weights=weights,bind=bind,shape=shape,orient=rig['t_pose_world'],rotations=rotations,translation=rng.normal(size=(pose_batch,3)).astype(np.float32),align=np.array([.1,.2,.3],np.float32));inputs={k:np.ascontiguousarray(v) for k,v in inputs.items()};np.savez(p/'in.npz',**inputs);a={k:torch.from_numpy(v).to(device) for k,v in inputs.items()}
   model=BatchedSkinning(inputs['parents'],a['weights'],a['bind'],a['shape'],joint_orient=a['orient'],mode='dense');expected=dict(inverse=model.inverse_bind_transform,local_rotations=model.local_rotations,local_translations=model.local_translations)
   for absolute in [False,True]:
    for align in [False,True]:
     world=model.forward_kinematics(local_rotations=a['rotations'],global_translation=a['translation'],align_translation=a['align'] if align else None,absolute_pose=absolute);key=f'{int(absolute)}{int(align)}';expected['world'+key]=world;expected['vertices'+key]=model.linear_blend_skinning(world)
   subprocess.run([binary,device,str(p/'in.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    for k,v in expected.items():
     x=v.cpu().numpy();y=actual[k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(device,bind_batch,pose_batch,k,np.max(abs(x-y)),np.count_nonzero(x!=y))
   cases.append([device,bind_batch,pose_batch])
print(json.dumps(dict(exact=True,cases=cases,fields=11)))
