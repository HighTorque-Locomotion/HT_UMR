"""Offline field-by-field dtype, shape and exact-value artifact comparison."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
left,right,report=map(Path,sys.argv[1:4])
a=np.load(left,allow_pickle=True);b=np.load(right,allow_pickle=True)
assert set(a.files)==set(b.files),(a.files,b.files)
fields={}
for key in a.files:
    x,y=a[key],b[key]
    equal=x.shape==y.shape and x.dtype==y.dtype and (np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes())
    fields[key]=dict(exact=bool(equal),shape=list(x.shape),dtype=str(x.dtype))
    if not x.dtype.hasobject:
        fields[key].update(reference_sha256=hashlib.sha256(x.tobytes()).hexdigest(),native_sha256=hashlib.sha256(y.tobytes()).hexdigest())
    if x.dtype.kind in 'fiu' and x.shape==y.shape:fields[key]['max_abs']=float(np.max(np.abs(x.astype(float)-y.astype(float)))) if x.size else 0.
result=dict(reference=str(left),native=str(right),exact=all(v['exact'] for v in fields.values()),fields=fields)
report.write_text(json.dumps(result,indent=2));print(json.dumps(dict(exact=result['exact'],fields=len(fields))))
assert result['exact'],{k:v for k,v in fields.items() if not v['exact']}
