"""Compare native trajectory diagnostics and production region audit artifacts."""
import json,sys
from pathlib import Path
import numpy as np
p=Path(sys.argv[1]); report={}
audit=p/(sys.argv[2] if len(sys.argv)>2 else "native_audit")
for tag,left,right in [('trajectory',p/'trajectory_oracle/trajectory.npz',p/'native_trace.npz'),('mapping',p/'trajectory_oracle/audit/mapping.npz',audit/'mapping.npz')]:
    a=np.load(left,allow_pickle=True);b=np.load(right,allow_pickle=True);r={}
    assert set(a.files)==set(b.files),(tag,a.files,b.files)
    for k in a.files:
        x,y=a[k],b[k]
        same=x.dtype==y.dtype and x.shape==y.shape and (np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes())
        r[k]={'exact':same}
        if not same:
            r[k].update(expected=str(x)[:200],actual=str(y)[:200],max_abs=float(np.max(np.abs(x.astype(float)-y.astype(float)))) if x.dtype.kind in 'fiu' else None)
    report[tag]=r
for tag,left,right in [('status',p/'trajectory_oracle/trajectory.npz.json',p/'native_trace.npz.json'),('source_audit',p/'trajectory_oracle/audit/source_binding_audit.json',audit/'source_binding_audit.json'),('mapping_audit',p/'trajectory_oracle/audit/mapping.json',audit/'mapping.json')]:
    a=json.loads(left.read_text());b=json.loads(right.read_text());report[tag]={'exact':a==b}
    if a!=b: report[tag].update(expected=a,actual=b)
print(json.dumps(report,indent=2));(p/'trajectory_parity.json').write_text(json.dumps(report,indent=2))
assert all(v['exact'] for tag in ['trajectory','mapping'] for v in report[tag].values())
assert all(report[tag]['exact'] for tag in ['status','source_audit','mapping_audit'])
