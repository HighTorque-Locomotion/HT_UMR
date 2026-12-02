"""Offline original/native mapping capture parity."""
import json,subprocess,sys
from pathlib import Path
import numpy as np
binary,root,config,slots,work=sys.argv[1:];w=Path(work);w.mkdir(parents=True,exist_ok=False)
common=['--config',config,'--slots',slots]
subprocess.run([sys.executable,str(Path(root)/'scripts/local_regions/capture.py'),*common,'--out',str(w/'reference')],check=True)
subprocess.run([binary,'capture-regions','--root',root,*common,'--out',str(w/'native')],check=True)
with np.load(w/'reference/mapping.npz',allow_pickle=True) as a,np.load(w/'native/mapping.npz',allow_pickle=True) as b:
 assert a.files==b.files,(a.files,b.files)
 for k in a.files:
  x,y=a[k],b[k];assert x.dtype==y.dtype and x.shape==y.shape and (np.array_equal(x,y) if x.dtype.kind=='O' else x.tobytes()==y.tobytes()),(k,x.shape,y.shape,np.max(abs(x-y)) if x.dtype.kind in 'fi' and x.shape==y.shape else None)
 fields=len(a.files)
x=json.loads((w/'reference/mapping.json').read_text());y=json.loads((w/'native/mapping.json').read_text());assert x==y,(x,y)
result=dict(exact=True,arrays=fields,report=True);(w/'parity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
