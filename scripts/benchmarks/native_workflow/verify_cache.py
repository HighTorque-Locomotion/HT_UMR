"""Offline exact cache comparison; hashing is not a runtime dependency."""
from pathlib import Path
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3] / 'scripts'))
from source_feature_storage import load_cache

a,b = map(load_cache,sys.argv[1:3])
assert list(a)==list(b)
records=[]
for key,x in a.items():
    y=b[key]
    assert x.shape==y.shape and x.dtype==y.dtype,key
    hx=hashlib.sha256(x.tobytes(order='A')).hexdigest()
    hy=hashlib.sha256(y.tobytes(order='A')).hexdigest()
    assert hx==hy,key
    records.append(dict(key=key,shape=list(x.shape),dtype=x.dtype.str,nbytes=x.nbytes,sha256=hx))
report=dict(equal=True,arrays=len(records),total_bytes=sum(x['nbytes'] for x in records),records=records,scope='cache read/write only; not retargeting')
Path(sys.argv[3]).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='records'}))
