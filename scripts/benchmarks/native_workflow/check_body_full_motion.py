import sys,json,subprocess,hashlib
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
from source_feature_storage import load_cache
# This is an offline oracle only. Both paths read the original motion and model.
torch.set_num_threads(1)
binary,oracle,model,motion,destination=sys.argv[1:6]
out=Path(destination);out.mkdir(parents=True,exist_ok=True)
sequence=common.load_smplx_npz_motion(Path(motion));frames=np.arange(len(sequence['pose_aa']),dtype=np.int32)
vertices,joints,_=common.smplx_motion_vertices_joints(sequence,frames,Path(model),batch_size=32,device='cuda',smplx_batch_size=300,smplx_batch_size_max=300)
subprocess.run([binary,motion,model,str(out/'native.npycache'),'cuda','300','300'],check=True)
actual=load_cache(out/'native.npycache');report=dict(frames=len(frames),batch_size=300,device='cuda',fields={})
for key,value in dict(vertices=vertices,joints=joints).items():
 candidate=actual[key]
 exact=value.shape==candidate.shape and value.dtype==candidate.dtype
 for start in range(0,len(value),100):exact=exact and value[start:start+100].tobytes()==candidate[start:start+100].tobytes()
 report['fields'][key]=dict(shape=list(value.shape),dtype=str(value.dtype),exact=exact,reference_sha256=hashlib.sha256(value.tobytes()).hexdigest(),native_sha256=hashlib.sha256(candidate.tobytes()).hexdigest())
 assert exact,key
(out/'parity.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
