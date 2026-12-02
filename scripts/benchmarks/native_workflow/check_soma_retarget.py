import json,os,subprocess,sys,shutil
from pathlib import Path
import numpy as np
binary,root,config,slots,assets,work=sys.argv[1:];w=Path(work);w.mkdir(parents=True,exist_ok=False)
env=dict(os.environ,UMR_SOMA_ASSETS_PATH=assets,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
common=['--config',config,'--slots',slots,'--out',str(w/'result.npz')]
for kind,prefix in [('reference',[sys.executable,str(Path(root)/'scripts/retarget_smpl_to_humanoid_surface_vector.py')]),('native',[binary,'retarget','--root',root])]:
 with (w/(kind+'.log')).open('w') as log:subprocess.run(prefix+common,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 if kind=='reference':shutil.copy2(w/'result.npz',w/'reference.npz')
with np.load(w/'reference.npz',allow_pickle=True) as x,np.load(w/'result.npz',allow_pickle=True) as y:
 assert x.files==y.files
 for k in x.files:
  a,b=x[k],y[k];assert a.dtype==b.dtype and a.shape==b.shape and (np.array_equal(a,b) if a.dtype.kind=='O' else a.tobytes()==b.tobytes()),(k,a.shape,b.shape,np.max(abs(a-b)) if a.dtype.kind in 'fi' and a.shape==b.shape else None)
 result=dict(exact=True,arrays=len(x.files),frames=len(x['qpos']))
(w/'parity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
