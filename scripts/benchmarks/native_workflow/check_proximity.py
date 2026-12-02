"""Offline clipping and trimesh proximity candidate/order/normal oracle."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np,trimesh
binary,scripts=sys.argv[1:];sys.path.insert(0,str(Path(scripts)/'local_regions'))
from clipped_surface import clipped_mesh
rng=np.random.default_rng(103)
cases=[]
for n in [1,5,50,301]:
 vertices=rng.normal(size=(n*3,3));faces=np.arange(n*3).reshape(-1,3)
 for lo,hi in [(np.full(3,-np.inf),np.full(3,np.inf)),(np.full(3,-.8),np.full(3,.8))]:cases.append((vertices,faces,lo,hi,rng.normal(size=(17,3))))
cube=trimesh.creation.box();cases.append((cube.vertices,cube.faces,np.full(3,-1.),np.full(3,1.),np.array([[0,0,0],[1,1,1],[.5,0,0],[0,0,2.]])))
cases.append((np.array([[0.,0,0],[0,0,0],[0,0,0]]),np.array([[0,1,2]]),np.full(3,-1.),np.full(3,1.),np.empty((0,3))))
with tempfile.TemporaryDirectory() as tmp:
 w=Path(tmp)
 for i,(v,f,lo,hi,points) in enumerate(cases):
  clipped,faces,geoms=clipped_mesh(v,f,7,lo,hi);expected=dict(vertices=clipped,faces=faces,geoms=geoms)
  if len(faces) and len(points):
   mesh=trimesh.Trimesh(vertices=clipped,faces=faces,process=False);candidates=trimesh.proximity.nearby_faces(mesh,points);p,d,t=trimesh.proximity.closest_point(mesh,points)
   expected.update(points=p,distance=d,triangle_id=t,normals=mesh.face_normals,candidate_ids=np.concatenate(candidates),candidate_counts=np.array(list(map(len,candidates)),np.int64))
  np.savez(w/'input.npz',vertices=v,faces=f.astype(np.int64),lo=lo,hi=hi,queries=points,geom=np.array([7],np.int64))
  subprocess.run([binary,str(w/'input.npz'),str(w/'output.npz')],check=True)
  with np.load(w/'output.npz') as actual:
   for key,a in expected.items():
    b=actual[key];assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),(i,key,a.shape,b.shape,np.max(abs(a-b)) if a.size and a.shape==b.shape else None)
print(json.dumps(dict(exact=True,cases=len(cases))),flush=True)
