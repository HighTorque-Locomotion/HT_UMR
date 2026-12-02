import sys,tempfile,subprocess,json,pickle
from pathlib import Path
import numpy as np
rng=np.random.default_rng(705);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for protocol in range(6):
  for fortran in [False,True]:
   arrays={'float':rng.normal(size=(17,9)).astype(np.float32),'double':rng.normal(size=(17,9)),'integer':np.arange(153,dtype=np.int64).reshape(17,9),'unicode':np.array(['中文','abc']),'bytes':np.array([b'abc',b'xyz']),'bool':np.array([True,False]),'scalar':np.array(-1.2),'empty':np.zeros((0,3),np.float32)}
   if fortran:arrays={k:np.asfortranarray(v) if v.ndim>1 else v for k,v in arrays.items()}
   (p/'in.pkl').write_bytes(pickle.dumps(arrays,protocol=protocol));subprocess.run([sys.argv[1],str(p/'in.pkl'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    for key,value in arrays.items():assert value.shape==actual[key].shape and value.dtype==actual[key].dtype and value.tobytes()==actual[key].tobytes(),(protocol,fortran,key)
   count+=1
 if len(sys.argv)>2:
  path=Path(sys.argv[2]);subprocess.run([sys.argv[1],str(path),str(p/'out.npz')],check=True);expected=pickle.loads(path.read_bytes(),encoding='latin1')
  with np.load(p/'out.npz') as actual:
   for key,value in expected.items():assert value.tobytes()==actual[key].tobytes(),key
  count+=1
print(json.dumps(dict(exact=True,cases=count)))
