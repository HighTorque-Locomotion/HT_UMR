"""SOMA template rig numeric input and public skeleton derivation oracle."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np,torch
from soma.io import load_rig_from_usd
from soma.procedural_transforms import derive_soma_rig_without_procedural_joints,load_soma_procedural_transform_definition
binary,assets=sys.argv[1:];torch.set_num_threads(1);w=Path(assets)
public=load_soma_procedural_transform_definition(w/'SOMA_procedural_transforms.json').public_joint_names
with tempfile.TemporaryDirectory() as t:
 p=Path(t);count=0
 for mesh in ['c_skin_mid','c_skin_lo','c_skin_xlo']:
  rig=load_rig_from_usd(w/'SOMA_template_rig.usda',skin_mesh_name=mesh)
  expected=derive_soma_rig_without_procedural_joints(rig,public)
  subprocess.run([binary,str(w/'SOMA_template_rig.usda'),mesh,str(w/'SOMA_procedural_transforms.json'),str(p/'raw.npz'),str(p/'public.npz')],check=True)
  for file,ref in [('raw',rig),('public',expected)]:
   with np.load(p/(file+'.npz')) as a:
    assert set(a.files)==set(ref)-{'uv_data'},(file,set(a.files),set(ref))
    for k in a.files:
     x=np.asarray(ref[k]);y=a[k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(mesh,file,k,x.shape,y.shape,np.max(abs(x-y)) if x.dtype.kind in 'fi' and x.shape==y.shape else None)
   count+=1
print(json.dumps(dict(exact=True,cases=count,scope='numeric rig fields; UV metadata not used by body inference')))
