from pathlib import Path
import json,subprocess,sys,tempfile
import numpy as np
rng=np.random.default_rng(8);count=0
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 for n in [0,1,2,3,4,15,16,17,32,64,127,256,512]:
  samples=[rng.normal(size=n),rng.integers(-2,3,size=n).astype(float),np.zeros(n),np.arange(n,dtype=float)[::-1].copy()]
  if n:samples.append(np.r_[np.full(n//2,np.nan),np.zeros(n-n//2)])
  for values in samples:
   for kth in sorted(set([0,min(2,n-1),n//2,n-1])) if n else [-1]:
    np.savez(root/'input.npz',values=values)
    r=subprocess.run([sys.argv[1],str(root/'input.npz'),str(root/'output.npz'),str(kth)],capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    got=np.load(root/'output.npz');assert np.array_equal(got['argsort'],np.argsort(values)),(n,kth,'argsort',values)
    if n:assert np.array_equal(got['argpartition'],np.argpartition(values,kth)),(n,kth,'argpartition',values)
    count+=1
print(json.dumps(dict(exact=True,cases=count,reference=np.__version__,cpu_avx512=np.core._multiarray_umath.__cpu_features__['AVX512F'])))
