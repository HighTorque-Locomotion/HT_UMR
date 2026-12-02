import json,random,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
count=0
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'out.npz'
    for seed in [0,1,71,2**32-1]:
        for n in [1,2,17,4096,10001]:
            rng=np.random.RandomState(seed);python=random.Random(seed)
            uniform=rng.random_sample(1001).tolist();normal=rng.randn(1001).tolist()
            perm=rng.permutation(n);choices=rng.choice(n,1001,replace=True)
            py=[]
            for i in range(1001):normal.append(rng.randn());uniform.append(rng.random_sample());py.append(python.uniform(-.05,.05))
            subprocess.run([sys.argv[1],str(seed),str(n),str(p)],check=True)
            actual=np.load(p)
            for k,v in dict(uniform=uniform,normal=normal,python=py,permutation=perm,choices=choices).items():
                v=np.asarray(v);assert v.dtype==actual[k].dtype and v.tobytes()==actual[k].tobytes(),(seed,n,k,np.max(np.abs(v-actual[k])))
            count+=1
print(json.dumps(dict(exact=True,cases=count)))
