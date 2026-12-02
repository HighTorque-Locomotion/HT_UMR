import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for mode in range(4):
  values={'names':np.array(['left','右侧',''],dtype=object),'scalar':np.array({'a':[1,2.5,'中文'],'b':None},dtype=object)}
  if mode%2:values['names']=np.asfortranarray(np.array([['a','b'],['c','d']],dtype=object))
  np.savez(p/'input.npz',**values);destination=p/('cache.npycache' if mode<2 else 'output.npz')
  subprocess.run([sys.argv[1],'copy-cache',str(p/'input.npz'),str(destination)],check=True)
  if mode<2:subprocess.run([sys.argv[1],'copy-cache',str(destination),str(p/'output.npz')],check=True)
  with np.load(p/'output.npz',allow_pickle=True) as actual:
   for key,value in values.items():assert value.shape==actual[key].shape and value.dtype==actual[key].dtype and value.tolist()==actual[key].tolist(),(mode,key)
  if mode<2:
   import shutil;shutil.rmtree(destination)
  count+=1
print(json.dumps(dict(exact=True,cases=count)))
