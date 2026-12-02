"""Pin native binary64 matmul dispatch to the NumPy 1.26.4 reference."""
from pathlib import Path
import json, subprocess, sys, tempfile
import numpy as np
rng=np.random.default_rng(713)
count=0
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 cases=[]
 for m,k,n in [(1,3,3),(2,3,3),(3,3,35),(1,31,1),(35,400,35),(36,1536,36),(0,3,3),(3,0,3),(3,1,5),(3,3,1)]:
  for a_f,b_f in [(False,False),(True,False),(False,True),(True,True)]:
   a=rng.normal(size=(m,k));b=rng.normal(size=(k,n))
   if a_f:a=np.asfortranarray(a)
   if b_f:b=np.asfortranarray(b)
   cases.append((a,b,False,a@b))
 for rows,cols in [(1,1),(1,35),(3,1),(3,3),(512,35),(1536,36)]:
  a=rng.normal(size=(rows,cols));cases.append((a,a,True,a.T@a))
 for a,b,gram,expected in cases:
  src=root/'in.npz';dst=root/'out.npz';np.savez(src,a=a,b=b)
  run=subprocess.run([sys.argv[1],str(src),str(dst),'gram' if gram else 'matmul'],capture_output=True,text=True)
  assert run.returncode==0,run.stderr
  actual=np.load(dst)['result']
  assert actual.shape==expected.shape
  assert actual.tobytes()==expected.tobytes(),(a.shape,b.shape,gram,np.max(np.abs(actual-expected)))
  count+=1
print(json.dumps(dict(exact=True,cases=count,reference=np.__version__)))
