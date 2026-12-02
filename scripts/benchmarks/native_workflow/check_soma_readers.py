"""Offline raw SOMA USD/BVH parser oracle; shape-path resolver tested separately."""
import json,sys,subprocess,tempfile
from pathlib import Path
import numpy as np
binary,scripts,usd,*motions=sys.argv[1:];sys.path.insert(0,scripts)
import soma_source
cases=[('usd',usd,soma_source.load_soma_usd_template(usd))]+[('bvh',p,soma_source.load_soma_bvh_motion(p,usd)) for p in motions]
with tempfile.TemporaryDirectory() as t:
 w=Path(t)
 for mode,path,expected in cases:
  subprocess.run([binary,mode,path,usd,str(w/'data.npz'),str(w/'metadata.json')],check=True)
  metadata=json.loads((w/'metadata.json').read_text());arrays=np.load(w/'data.npz')
  for k,v in expected.items():
   if isinstance(v,np.ndarray):
    a=arrays[k];assert a.shape==v.shape and a.dtype==v.dtype and a.tobytes()==v.tobytes(),(mode,k,v.dtype,a.dtype,np.max(abs(v-a)) if v.shape==a.shape and v.size else None)
   else:assert metadata[k]==v,(mode,k,metadata.get(k),v)
print(json.dumps(dict(exact=True,cases=len(cases))))
