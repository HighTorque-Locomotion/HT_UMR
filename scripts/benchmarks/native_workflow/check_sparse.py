import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
rng=np.random.default_rng(331);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for n in [2,5,30,120,3943]:
  for cols in [1,3,32]:
   A=sparse.diags([np.full(n-2,.01),np.full(n-1,-.3),np.full(n,2.),np.full(n-1,-.3),np.full(n-2,.01)],[-2,-1,0,1,2],format='csc');rhs=np.asfortranarray(rng.normal(size=(n,cols)));expected=np.asarray(spsolve(A,rhs)).reshape(n,cols)
   np.savez(p/'in.npz',colptr=A.indptr.astype(np.int32),rows=A.indices.astype(np.int32),values=A.data,rhs=rhs)
   subprocess.run([sys.argv[1],str(p/'in.npz'),str(p/'out.npz')],check=True)
   actual=np.load(p/'out.npz')['result'];assert actual.shape==expected.shape and actual.tobytes()==expected.tobytes(),(n,cols,np.max(np.abs(actual-expected)))
   count+=1
print(json.dumps(dict(exact=True,cases=count)))
