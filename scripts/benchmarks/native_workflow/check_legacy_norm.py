"""Pinned-platform einsum reduction order, with rounding-discriminating inputs."""
import json,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
r=np.random.default_rng(374)
x=r.normal(size=(100000,3))
x[50000:]*=np.exp2(r.integers(-400,400,size=(50000,3)))
x=np.vstack([x,np.zeros((1,3)),-np.zeros((1,3)),[np.inf,1,2],[1,np.inf,2],[1,2,np.inf]])
expected=np.sqrt(np.einsum('ij,ij->i',x,x))
row=np.sqrt(np.sum(x*x,axis=1))
discriminating=int(np.count_nonzero(expected.view(np.uint64)!=row.view(np.uint64)))
assert discriminating>100,'fixture must distinguish reduction orders'
with tempfile.TemporaryDirectory() as d:
 p=Path(d);np.savez(p/'in.npz',x=x)
 subprocess.run([sys.argv[1],str(p/'in.npz'),str(p/'out.npz')],check=True)
 with np.load(p/'out.npz') as z:
  y=z['norms'];assert expected.tobytes()==y.tobytes(),(int(np.count_nonzero(expected.view('u8')!=y.view('u8'))),'einsum mismatch')
print(json.dumps({'exact':True,'rows':len(x),'rounding_discriminating_rows':discriminating,'numpy':np.__version__}))
