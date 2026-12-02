"""Offline exact template, slot-binding and rigid-body transport comparison."""
import json,sys,subprocess
from pathlib import Path
import numpy as np
import torch
root,binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import character_surface_retarget_common as ref
torch.set_num_threads(1)
rng=np.random.default_rng(814)
xml=root/'assets/mimickit/humanoid.xml';motion=root/'sample_data/humanoid_character/humanoid_spinkick.pkl'
seq=ref.load_mimickit_motion_file(motion)
transforms=ref.motion_body_transforms(seq,np.arange(len(seq['frames']),dtype=np.int32),xml)
reports=[]
for convert in [False,True]:
 case=out/str(int(convert));case.mkdir()
 template=ref.build_character_surface_template(xml,'body:pelvis',to_smpl_frame=convert)
 slots=template['vertices_smpl'][rng.choice(len(template['vertices_smpl']),73,replace=False)]
 slots=slots+rng.normal(0,.003,slots.shape).astype(np.float32)
 vectors=rng.normal(size=slots.shape).astype(np.float32)
 np.savez(case/'input.npz',slots=slots,vectors=vectors)
 binding=ref.bind_character_slots(slots,template,to_smpl_frame=convert)
 expected={'template/'+k:v for k,v in template.items() if isinstance(v,np.ndarray)}
 expected.update({'binding/'+k:v for k,v in binding.items() if isinstance(v,np.ndarray)})
 expected.update({'projection/'+k:v for k,v in binding['binding'].items()})
 points,normals=ref.character_slots_to_world(binding,transforms,to_smpl_frame=convert)
 expected.update(world_points=points,world_normals=normals,normal_targets=ref.character_tpose_normals_to_world_targets(vectors,binding,transforms,to_smpl_frame=convert))
 np.savez(case/'reference.npz',**expected)
 subprocess.run([str(binary),str(xml),str(motion),str(case/'input.npz'),str(case/'native.npz'),str(int(convert))],check=True)
 with np.load(case/'native.npz',allow_pickle=True) as actual:
  assert set(actual.files)==set(expected),(actual.files,list(expected))
  for key,x in expected.items():
   y=actual[key];assert x.shape==y.shape,(key,x.shape,y.shape)
   if x.dtype.kind in 'UO':assert x.tolist()==y.tolist(),key
   else:assert x.dtype==y.dtype and x.tobytes()==y.tobytes(),(key,float(np.max(np.abs(x-y))),int(np.count_nonzero(x!=y)))
 reports.append({'convert':convert,'frames':len(seq['frames']),'fields':len(expected),'exact':True})
 print(reports[-1],flush=True)
(out/'report.json').write_text(json.dumps(reports,indent=2)+'\n')
