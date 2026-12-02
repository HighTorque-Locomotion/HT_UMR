import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for seed in [0,1,42,1000,2**32-1,2**32,2**64-1]:
  rng=np.random.default_rng(seed);subprocess.run([sys.argv[1],str(seed),str(p/'out.npz')],check=True)
  with np.load(p/'out.npz') as actual:
   for index,(n,k) in enumerate([(1,0),(1,1),(2,1),(20,8),(100,32),(4096,456),(10001,400),(10001,1),(17,17)]):
    expected=rng.choice(n,size=k,replace=False);assert expected.tobytes()==actual[str(index)].tobytes(),(seed,n,k);count+=1
print(json.dumps(dict(exact=True,cases=count)))
