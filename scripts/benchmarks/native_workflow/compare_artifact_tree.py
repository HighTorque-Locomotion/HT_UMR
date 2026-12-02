"""Offline exact artifact comparison, including Torch checkpoint state."""
import json,sys
from pathlib import Path
import numpy as np,torch
reference,output,report=map(Path,sys.argv[1:])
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
files=[]
for file in reference.rglob('*'):
 if not file.is_file():continue
 rel=file.relative_to(reference);native=output/rel;assert native.exists(),rel
 if file.suffix=='.npz':
  a=np.load(file,allow_pickle=True);b=np.load(native,allow_pickle=True);assert a.files==b.files,rel
  for k in a.files:equal(a[k],b[k],str(rel)+'.'+k)
 elif file.suffix=='.pt':equal(torch.load(file,weights_only=False,map_location='cpu'),torch.load(native,weights_only=False,map_location='cpu'),str(rel))
 else:assert file.read_bytes()==native.read_bytes(),rel
 files.append(str(rel))
report.write_text(json.dumps(dict(exact=True,files=files),indent=2)+"\n")
print(dict(exact=True,files=files))
