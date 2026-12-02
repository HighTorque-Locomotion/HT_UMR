import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
rng=np.random.default_rng(946);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for n in [1,2,16,17,24,100,1000,10000]:
  for mode in range(3):
   vertices=rng.normal(size=(n,3));points=rng.normal(size=(100,3));faces=rng.integers(0,max(n*10,100),n*5,dtype=np.int32)
   if mode==1:vertices=np.round(vertices)
   if mode==2:vertices[:]=0
   _,expected=cKDTree(vertices).query(points,k=min(n,24));expected=np.asarray(expected).reshape(100,-1);s=set()
   for value in faces:s.add(int(value))
   order=np.fromiter(s,dtype=np.int32);np.savez(p/'in.npz',vertices=vertices,points=points,faces=faces);subprocess.run([sys.argv[1],str(p/'in.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    assert expected.tobytes()==actual['indices'].tobytes(),(n,mode,'nearest')
    assert order.tobytes()==actual['set_order'].tobytes(),(n,mode,'set')
   count+=1
print(json.dumps(dict(exact=True,cases=count)))
