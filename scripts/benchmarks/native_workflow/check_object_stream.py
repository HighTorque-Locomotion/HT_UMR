"""Chunked forward/reverse object workflow with one reusable object template."""
import json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
binary,repo,configs,assets,work=sys.argv[1:];p=Path(work);p.mkdir(parents=True,exist_ok=False)
for name in os.environ.get('UMR_OBJECT_CASES','contact,soft,hard').split(','):
 config=Path(configs)/(name+'.json');c=json.loads(config.read_text());dest=p/name;dest.mkdir()
 common=['--config',str(config),'--slots',c['correspondence']['slots'],'--out',str(dest/'result.npz'),'--stream-chunk-frames',os.environ.get('UMR_STREAM_CHUNK','7')]
 for kind,prefix in [('reference',[sys.executable,str(Path(repo)/'scripts/retarget_smpl_to_humanoid_surface_vector_batch.py')]),('native',[binary,'retarget-batch','--root',repo])]:
  with (dest/(kind+'.log')).open('w') as log:subprocess.run(prefix+common,env=dict(os.environ,UMR_SOMA_ASSETS_PATH=assets,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,check=True)
  if kind=='reference':shutil.copy2(dest/'result.npz',dest/'reference.npz')
 with np.load(dest/'reference.npz',allow_pickle=True) as x,np.load(dest/'result.npz',allow_pickle=True) as y:
  assert x.files==y.files
  for k in x.files:
   a,b=x[k],y[k];assert a.dtype==b.dtype and a.shape==b.shape and (np.array_equal(a,b) if a.dtype.hasobject else a.tobytes()==b.tobytes()),(name,k,float(np.max(abs(a-b))) if a.dtype.kind in 'fi' else None)
  report=dict(exact=True,case=name,frames=len(x['qpos']),fields=len(x.files))
 print(json.dumps(report),flush=True)
