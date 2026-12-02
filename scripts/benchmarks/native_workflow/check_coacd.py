import os,sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np,trimesh,coacd
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for case in range(2):
  mesh=trimesh.creation.box(extents=[.5,.3,.9]) if case==0 else trimesh.creation.icosphere(subdivisions=1)
  if case:mesh.vertices[mesh.vertices[:,2]>0,0]*=.3
  vertices=np.asarray(mesh.vertices,np.float64);faces=np.asarray(mesh.faces,np.int32)
  expected=coacd.run_coacd(coacd.Mesh(vertices,faces),threshold=.03,max_convex_hull=32,preprocess_resolution=50,mcts_iterations=200)
  np.savez(p/'input.npz',vertices=vertices,faces=faces)
  subprocess.run([sys.argv[1],str(p/'input.npz'),str(p/'out.npz')],check=True)
  with np.load(p/'out.npz') as actual:
   assert len(actual.files)==len(expected)*2
   for i,(v,f) in enumerate(expected):
    for k,a in [('vertices',v),('faces',f)]:
     b=actual[f'{k}_{i}'];assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),(case,i,k)
  print(json.dumps(dict(exact=True,case=case,parts=len(expected))),flush=True)
