"""Cold per-joint linear RBF + sparse position regression oracle."""
import json,subprocess,sys,tempfile,os
from pathlib import Path
import torch,numpy as np
from scipy.sparse import csc_matrix
from soma.io import load_rig_from_usd
from soma.procedural_transforms import derive_soma_rig_without_procedural_joints,load_soma_procedural_transform_definition
from soma.geometry.skeleton_transfer import SkeletonTransfer
binary,assets=sys.argv[1:3];torch.set_num_threads(1);w=Path(assets);rng=np.random.default_rng(269)
diagnostic=len(sys.argv)>3 and sys.argv[3]=='--diagnostic-deterministic'
if diagnostic:
 torch.use_deterministic_algorithms(True)
 os.environ['UMR_REGRESSOR_DIAGNOSTIC_DETERMINISTIC']='1'
public=load_soma_procedural_transform_definition(w/'SOMA_procedural_transforms.json').public_joint_names
rig=derive_soma_rig_without_procedural_joints(load_rig_from_usd(w/'SOMA_template_rig.usda',skin_mesh_name='c_skin_mid'),public)
with np.load(w/'SOMA_neutral.npz') as a:ids=a['lod_mid_to_low'];excluded=np.concatenate([a['segment_eye_bags'],a['segment_mouth_bag']])
weights=csc_matrix((rig['skinning_weights_data'],rig['skinning_weights_indices'],rig['skinning_weights_indptr']),shape=rig['skinning_weights_shape']).toarray()[ids]
v=rig['bind_shape'][ids];inv=np.full(len(rig['bind_shape']),-1,np.int64);inv[ids]=np.arange(len(ids));exclude=inv[excluded];exclude=exclude[exclude>=0];bind=rig['bind_pose_world'];parents=rig['joint_parent_ids']
with tempfile.TemporaryDirectory() as t:
 p=Path(t);cases=0
 for device in ['cpu','cuda:0']:
  get=lambda a:torch.from_numpy(a).to(device)
  ref=SkeletonTransfer(get(parents),get(bind),get(v),get(weights),vertex_ids_to_exclude=get(exclude),use_warp_for_rotations=False)
  for batch in [1,3]:
   x=np.repeat(v[None],batch,0)+rng.normal(size=(batch,len(v),3)).astype(np.float32)*.1
   expected=ref.fit_joint_positions(get(x)).cpu().numpy();matrix=ref.sparse_rbf_matrix
   np.savez(p/'in.npz',parents=parents,bind=bind,vertices=v,weights=weights,exclude=exclude,deformed=x)
   subprocess.run([binary,device,str(p/'in.npz'),str(p/'out.npz')],check=True)
   fields=dict(mask=ref.regressor_mask.cpu().numpy(),crow=matrix.crow_indices().cpu().numpy(),cols=matrix.col_indices().cpu().numpy(),values=matrix.values().cpu().numpy(),positions=expected)
   with np.load(p/'out.npz') as a:
    for k,y in fields.items():assert y.shape==a[k].shape and y.dtype==a[k].dtype and y.tobytes()==a[k].tobytes(),(device,batch,k,np.max(abs(y-a[k])),np.count_nonzero(y!=a[k]))
   cases+=1
print(json.dumps(dict(exact=True,cases=cases,diagnostic_deterministic=diagnostic,joints=len(parents),vertices=len(v))))
