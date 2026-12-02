"""Offline full PiPlus preparation parity; Python is only the reference oracle."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
binary,root,mapping,report,slots,profile,work=sys.argv[1:]
w=Path(work);w.mkdir(parents=True,exist_ok=False)
common=['--mapping',mapping,'--mapping-report',report,'--slots',slots,'--profile',profile]
subprocess.run([sys.executable,str(Path(root)/'scripts/local_regions/prepare.py'),*common,'--out',str(w/'reference')],check=True)
subprocess.run([binary,'prepare-regions','--root',root,*common,'--out',str(w/'native')],check=True)
fields=0
for name in ['regions.npz','constrained_slots.npz']:
 with np.load(w/'reference'/name) as a,np.load(w/'native'/name) as b:
  assert a.files==b.files,(a.files,b.files)
  for k in a.files:
   x,y=a[k],b[k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(name,k,x.dtype,y.dtype,float(np.max(abs(x-y))) if x.dtype.kind in 'fi' else None)
   fields+=1
x=json.loads((w/'reference/region_audit.json').read_text());y=json.loads((w/'native/region_audit.json').read_text());assert x==y,(x,y)
result=dict(exact=True,slots=4096,arrays=fields,audit=True);(w/'parity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
