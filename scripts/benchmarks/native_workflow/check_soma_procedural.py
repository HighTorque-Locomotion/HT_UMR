"""Procedural constructor + all official extraction modes, CPU/CUDA."""
import json,sys,tempfile,subprocess
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from soma.io import load_rig_from_usd
from soma.procedural_transforms import load_soma_procedural_transform_definition,SOMAProceduralParameterTransform
binary,assets=sys.argv[1:];assets=Path(assets);torch.set_num_threads(1);rng=np.random.default_rng(654)
rig=load_rig_from_usd(assets/'SOMA_template_rig.usda',skin_mesh_name='c_skin_mid');base=json.loads((assets/'SOMA_procedural_transforms.json').read_text());cases=[]
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp)
 for mode in ['aligned_x_swing_twist','local_x_euler','local_x_swing_twist']:
  definition={**base,'rotation_extraction':mode};(p/'definition.json').write_text(json.dumps(definition));d=load_soma_procedural_transform_definition(p/'definition.json')
  model=SOMAProceduralParameterTransform(source_joint_names=d.public_joint_names,target_joint_names=rig['joint_names'],rotation_extraction_modes=d.rotation_extraction_modes,segments=d.segments,rotation_entries=d.rotation_entries,translation_entries=d.translation_entries,target_t_pose_world=rig['t_pose_world'],target_joint_parent_ids=rig['joint_parent_ids'],target_bind_pose_world=rig['bind_pose_world'])
  buffers={k:v.cpu().numpy() for k,v in model.named_buffers()};ns=len(d.public_joint_names);nt=len(rig['joint_names'])
  for device in ['cpu','cuda:0']:
   model=model.to(device);batch=3
   rotations=Rotation.from_rotvec(rng.normal(size=(batch*ns,3))*.4).as_matrix().astype(np.float32).reshape(batch,ns,3,3)
   world=np.repeat(rig['bind_pose_world'][None],batch,0);world[:,:,:3,3]+=rng.normal(size=(batch,nt,3)).astype(np.float32)*.1
   source_world=world[:,model.control_target_ids.cpu().numpy()];target_rotations=rig['t_pose_local'][:,:3,:3];target_translations=rig['t_pose_local'][:,:3,3]
   inputs=dict(rotations=rotations,source_world=source_world,target_world=world,target_rotations=target_rotations,target_translations=target_translations);np.savez(p/'in.npz',**inputs,**{k+'_strides':np.array(v.strides,np.int64)//v.itemsize for k,v in inputs.items()});a={k:torch.from_numpy(v).to(device) for k,v in inputs.items()}
   expected=dict(buffers,oriented=model.apply_source_joint_orient(a['rotations']),translated=model._apply_translation_parameters(a['target_world']),angles=model._twist_angles_from_source(a['rotations'],a['source_world']),twists=model.twist_rotations_from_source(a['rotations'],a['source_world']),expanded=model.expand_world_transforms_from_source_fk(a['rotations'],a['source_world'],a['target_rotations'],a['target_translations'],nt),angles_implicit=model._twist_angles_from_source(a['rotations']))
   subprocess.run([binary,str(p/'definition.json'),str(assets/'SOMA_template_rig.usda'),device,str(p/'in.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    for k,x in expected.items():
     if isinstance(x,torch.Tensor):x=x.detach().cpu().numpy()
     y=actual[k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(mode,device,k,x.shape,y.shape,np.max(abs(x.astype(float)-y.astype(float))),np.count_nonzero(x!=y))
   cases.append(dict(mode=mode,device=device,fields=len(expected)))
print(json.dumps(dict(exact=True,cases=cases)))
