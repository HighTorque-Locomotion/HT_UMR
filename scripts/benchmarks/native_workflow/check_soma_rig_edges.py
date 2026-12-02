"""Public-rig duplicate names and malformed CSC rejection regressions."""
import json,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
from soma.io import load_rig_from_usd
from soma.procedural_transforms import derive_soma_rig_without_procedural_joints
binary,asset=sys.argv[1:];rig=load_rig_from_usd(asset,skin_mesh_name='c_skin_xlo');names=list(rig['joint_names']);names[-1]=names[-2]
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp);(p/'names.json').write_text(json.dumps(names));np.savez(p/'in.npz',**{k:v for k,v in rig.items() if isinstance(v,np.ndarray)})
 expected=derive_soma_rig_without_procedural_joints(rig,names)
 subprocess.run([binary,str(p/'in.npz'),str(p/'names.json'),str(p/'out.npz')],check=True)
 with np.load(p/'out.npz') as actual:
  for k in ['joint_names','joint_parent_ids','bind_pose_world','bind_pose_local','t_pose_world','t_pose_local','skinning_weights_data','skinning_weights_indices','skinning_weights_indptr','skinning_weights_shape']:
   x=expected[k];y=actual[k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),k
 invalid=[]
 q={k:np.array(v,copy=True) for k,v in rig.items() if isinstance(v,np.ndarray)};q['skinning_weights_indptr']=q['skinning_weights_indptr'][:-1];invalid.append(q)
 q={k:np.array(v,copy=True) for k,v in rig.items() if isinstance(v,np.ndarray)};q['skinning_weights_indptr'][-1]=len(q['skinning_weights_data'])+10;invalid.append(q)
 q={k:np.array(v,copy=True) for k,v in rig.items() if isinstance(v,np.ndarray)};q['skinning_weights_indices'][0]=q['skinning_weights_shape'][0];invalid.append(q)
 for q in invalid:
  np.savez(p/'bad.npz',**q);result=subprocess.run([binary,str(p/'bad.npz'),str(p/'names.json'),str(p/'badout.npz')],capture_output=True,text=True);assert result.returncode==1 and 'Invalid SOMA CSC' in result.stderr,result
print(json.dumps(dict(duplicate_names_exact=True,malformed_csc_rejected=len(invalid))))
