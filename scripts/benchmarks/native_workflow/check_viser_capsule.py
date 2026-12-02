"""Trimesh 5.2.2 capsule geometry used by the original Viser renderer."""
import sys,json,subprocess
from pathlib import Path
import numpy as np,trimesh
binary,out=map(Path,sys.argv[1:]);binary=binary.resolve();out.mkdir(parents=True,exist_ok=False)
reports=[]
for i,(height,radius) in enumerate([(1.,1.),(.3,.04),(.031,.019),(.0,.1),(1.,0.),(0.,0.),(-.4,-.05),(1e-4,1e-4),(1e-3,1e-3),(2.,1e-7),(1e-8,1.),(13.234,5.1234),(1e9,1e9),(1e-5,1e-5)]):
 mesh=trimesh.creation.capsule(height=height,radius=radius,count=[16,32]);expected=dict(vertices=np.asarray(mesh.vertices,np.float32),faces=np.asarray(mesh.faces,np.uint32));dest=out/f'{i}.npz'
 subprocess.run([str(binary),repr(height),repr(radius),str(dest)],check=True)
 with np.load(dest) as z:
  for k,a in expected.items():
   b=z[k];assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(i,k,a.shape,b.shape,int(np.count_nonzero(a!=b)) if a.shape==b.shape else None)
 reports.append(dict(case=i,height=height,radius=radius,vertices=len(mesh.vertices),faces=len(mesh.faces),bytes_exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
