"""Compare native deployment artifacts with an offline reference (no runtime role)."""
import json,sys
from pathlib import Path
import numpy as np,torch
left,right=map(Path,sys.argv[1:])
def equal(a,b,key):
 if isinstance(a,torch.Tensor):assert isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and a.cpu().numpy().tobytes()==b.cpu().numpy().tobytes(),key
 elif isinstance(a,np.ndarray):assert isinstance(b,np.ndarray) and a.dtype==b.dtype and a.shape==b.shape and (np.array_equal(a,b) if a.dtype.hasobject else a.tobytes()==b.tobytes()),key
 elif isinstance(a,dict):
  assert list(a)==list(b),key
  for k in a:equal(a[k],b[k],key+'.'+str(k))
  if hasattr(a,'_metadata'):equal(a._metadata,b._metadata,key+'._metadata')
 elif isinstance(a,(list,tuple)):
  assert type(a)==type(b) and len(a)==len(b),key
  for i,(x,y) in enumerate(zip(a,b)):equal(x,y,key+'.'+str(i))
 else:assert type(a)==type(b) and (a==b or isinstance(a,float) and np.isnan(a) and np.isnan(b)),(key,a,b)
files=sorted(p.relative_to(left) for p in left.rglob('*') if p.is_file())
assert files==sorted(p.relative_to(right) for p in right.rglob('*') if p.is_file()),'file inventory'
for p in files:
 a,b=left/p,right/p
 if p.suffix=='.npz':
  with np.load(a,allow_pickle=True) as x,np.load(b,allow_pickle=True) as y:
   assert x.files==y.files,p
   for k in x.files:equal(x[k],y[k],str(p)+'.'+k)
 elif p.suffix=='.pt':equal(torch.load(a,weights_only=False,map_location='cpu'),torch.load(b,weights_only=False,map_location='cpu'),str(p))
 else:assert a.read_bytes()==b.read_bytes(),p
print(json.dumps(dict(exact=True,files=[str(p) for p in files])))
