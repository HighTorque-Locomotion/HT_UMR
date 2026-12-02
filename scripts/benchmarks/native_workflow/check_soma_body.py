import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
binary,scripts,assets=sys.argv[1:];sys.path.insert(0,scripts)
import soma_source
with tempfile.TemporaryDirectory() as t:
 w=Path(t)
 for lod in ['mid','low']:
  reference=soma_source.load_soma_bind_tpose_template(assets,lod)
  subprocess.run([binary,assets,lod,str(w/'body.npz'),str(w/'body.json')],check=True)
  with np.load(w/'body.npz') as actual:
   for k,v in reference.items():
    if isinstance(v,np.ndarray):
     a=actual[k];assert a.shape==v.shape and a.dtype==v.dtype and a.tobytes()==v.tobytes(),(lod,k,v.shape,a.shape,np.max(abs(a-v)) if v.shape==a.shape else None)
  assert json.loads((w/'body.json').read_text())=={k:v for k,v in reference.items() if not isinstance(v,np.ndarray)}
print(json.dumps(dict(exact=True,cases=2)))
