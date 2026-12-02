"""Offline Python-vs-Rust QP oracle. JSON is a test transport, not the C ABI."""
from pathlib import Path
import hashlib
import json
import pickle
import subprocess
import sys
import tempfile
import numpy as np
import scipy.sparse as sp
import clarabel

def csc(x):return dict(m=x.shape[0],n=x.shape[1],colptr=x.indptr.tolist(),rowval=x.indices.tolist(),nzval=x.data.tolist())
def bits(x):return np.asarray(x,dtype=np.float64).view(np.uint64).tolist()
settings=clarabel.DefaultSettings();settings.verbose=False
config={k:getattr(settings,k) for k in dir(settings) if not k.startswith('_') and not callable(getattr(settings,k))}
config['time_limit']=np.finfo(np.float64).max
cases=[];expected=[];dimensions=[]
def append(P,q,A,b,descriptors):
    cones=[getattr(clarabel,t)(d) for t,d in descriptors]
    solution=clarabel.DefaultSolver(P,q,A,b,cones,settings).solve()
    cases.append(dict(P=csc(P),q=q.tolist(),A=csc(A),b=b.tolist(),cones=[{t:d} for t,d in descriptors],settings=config))
    dimensions.append(len(q))
    expected.append(dict(status=str(solution.status),iterations=solution.iterations,x_bits=bits(solution.x),s_bits=bits(solution.s),z_bits=bits(solution.z),obj_val_bits=bits(solution.obj_val),obj_val_dual_bits=bits(solution.obj_val_dual),r_prim_bits=bits(solution.r_prim),r_dual_bits=bits(solution.r_dual)))
for n in [2,8,35,36,64]:
    P=sp.diags(np.arange(1,n+1,dtype=float),format='csc');q=-np.arange(1,n+1,dtype=float)
    A=sp.vstack([-sp.eye(n),sp.eye(n)],format='csc');b=np.r_[np.zeros(n),np.full(n,2.)]
    append(P,q,A,b,[('NonnegativeConeT',2*n)])
corpus_hash=None
if len(sys.argv)>3:
    # Trusted, locally generated historical capture; never part of runtime I/O.
    raw=Path(sys.argv[3]).read_bytes();corpus_hash=hashlib.sha256(raw).hexdigest()
    for P,q,A,b,cones in pickle.loads(raw):append(P,q,A,b,cones)
with tempfile.TemporaryDirectory() as tmp:
    source=Path(tmp)/'input.json';destination=Path(tmp)/'output.json';source.write_text(json.dumps(cases,allow_nan=False))
    subprocess.run([sys.argv[1],str(source),str(destination)],check=True)
    actual=json.loads(destination.read_text())
    differences=[]
    for i,(a,b) in enumerate(zip(expected,actual)):
        for key in a:
            if a[key]!=b[key]:differences.append(dict(case=i,dimension=dimensions[i],field=key))
    assert len(actual)==len(expected)
    report=dict(cases=len(cases),exact=not differences,differences=differences,corpus_sha256=corpus_hash,scope='independent QP replay; not native trajectory state-machine acceptance')
    if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({**report,'differences':differences[:10]}))
    assert not differences,differences[:5]
