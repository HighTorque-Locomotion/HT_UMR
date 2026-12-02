import sys,subprocess,tempfile,json
from pathlib import Path
import numpy as np,trimesh
sys.path.insert(0,sys.argv[2]+'/scripts')
from prepare_grail_object_mjcf import exact_convex_components
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for case in range(6):
  mesh=trimesh.creation.box()
  if case==1:mesh=trimesh.util.concatenate([mesh,mesh.copy().apply_translation([2,0,0])])
  if case==2:mesh.update_faces(np.arange(len(mesh.faces)-1))
  if case==3:mesh.update_faces(np.arange(len(mesh.faces)-2))
  if case==4:
   mesh=trimesh.creation.icosphere(subdivisions=1);mesh.vertices[mesh.vertices[:,2]>0,0]*=.3
  if case==5:mesh=trimesh.creation.icosphere(subdivisions=1)
  expected=exact_convex_components(mesh)
  np.savez(p/'in.npz',vertices=np.asarray(mesh.vertices,np.float64),faces=np.asarray(mesh.faces,np.int32))
  subprocess.run([sys.argv[1],str(p/'in.npz'),str(p/'out.npz')],check=True)
  with np.load(p/'out.npz') as actual:
   assert len(actual.files)==(len(expected)*2 if expected is not None else 0),(case,'parts',len(actual.files),None if expected is None else len(expected))
   for i,part in enumerate(expected or []):
    for k,v in dict(vertices=np.asarray(part.vertices),faces=np.asarray(part.faces,np.int32)).items():
     b=actual[f'{k}_{i}'];assert b.shape==v.shape and b.dtype==v.dtype and b.tobytes()==v.tobytes(),(case,i,k,v,b)
  print(json.dumps(dict(exact=True,case=case,parts=None if expected is None else len(expected))),flush=True)
