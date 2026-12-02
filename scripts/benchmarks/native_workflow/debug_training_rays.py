import sys,subprocess
from pathlib import Path
import numpy as np,trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector
sys.path.insert(0,sys.argv[2]);import build_correspondence_ae_dataset as b
root=Path(sys.argv[3]);a=np.load(root/'input.npz');v=a['vertices'];f=a['faces'];ids=np.unique(a['ids'])
m=trimesh.Trimesh(vertices=v,faces=f,process=False);ray=RayMeshIntersector(m)
centers=v[f[ids]].mean(axis=1);distance=max(2.*np.linalg.norm(v.max(0)-v.min(0)),1.)
origins=[];directions=[];expected=[]
for direction in b.exterior_first_hit_directions():
    origin=(centers+direction*distance)+(-direction)*1e-4
    dirs=np.repeat((-direction)[None],len(ids),axis=0)
    o=origin.astype(np.float32);d=trimesh.util.unitize(dirs.astype(np.float32))
    origins.append(o);directions.append(d);expected.append(ray._scene.run(o,d))
np.savez(root/'rays.npz',vertices=v,faces=f,origins=np.concatenate(origins),directions=np.concatenate(directions))
subprocess.run([sys.argv[1],str(root/'rays.npz'),str(root/'hits.npz')],check=True)
x=np.concatenate(expected);y=np.load(root/'hits.npz')['hits'];bad=np.flatnonzero(x!=y)
print('raw ray mismatches',len(bad),[(int(i),int(x[i]),int(y[i])) for i in bad[:20]])
np.savez(root/'ray_oracle.npz',hits=x,ids=ids,centers=centers,scale=np.array(ray._scale),distance=np.array(distance))
