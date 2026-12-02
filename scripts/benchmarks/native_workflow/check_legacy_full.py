"""Complete-motion compatibility against each corresponding old backend.

No timing claim: cold runs are for numerical acceptance, with no renderer.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from legacy_oracle import command
p=argparse.ArgumentParser()
for name in ['root','native','config','out']:p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--slots',type=Path);p.add_argument('--prepared',type=Path)
p.add_argument('--backends',nargs='+',default=['native','cpp','cpp_core'],choices=['native','cpp','cpp_core'])
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(a.root/'scripts'),str(a.root)]
import humanoid_retarget_pipeline as ref
cfg=ref._clean_config(ref.load_config(a.config));result=a.out/'result.npz';cfg.setdefault('retarget',{})['out']=str(result)
cf=a.out/'config.json';cf.write_text(json.dumps(cfg,indent=2))
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
cli=['--config',str(cf),'--out',str(result)]
if a.slots:cli+=['--slots',str(a.slots)]
reports=[]
provenance=[]
for backend in a.backends:
 for label in ['reference','native']:
  # Each command must publish its own result, never pass using a preceding run.
  result.unlink(missing_ok=True)
  if label=='reference':
   if a.prepared:cmd=command(a.root,a.root/'scripts/local_regions/retarget.py',['--config',str(cf),'--prepared',str(a.prepared),'--audit-dir',str(a.out/f'audit_{backend}_reference'),'--backend',backend])
   else:cmd=command(a.root,a.root/'scripts/retarget_accelerated.py',['--backend',backend,'--',*cli])
  else:
   cmd=[str(a.native),'retarget-accelerated','--root',str(a.root),'--backend',backend,'--',*cli]
   if a.prepared:cmd+=['--local-region-prepared',str(a.prepared),'--local-region-audit-dir',str(a.out/f'audit_{backend}_native')]
  executable=Path(cmd[0]).resolve()
  provenance.append(dict(backend=backend,label=label,command=cmd,executable=str(executable),executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest()))
  (a.out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
  with (a.out/f'{backend}_{label}.log').open('w') as log:subprocess.run(cmd,env=env,cwd=a.root,stdout=log,stderr=subprocess.STDOUT,check=True)
  assert result.is_file(),(backend,label,'did not publish result')
  shutil.copy2(result,a.out/f'{backend}_{label}.npz')
 with np.load(a.out/f'{backend}_reference.npz',allow_pickle=True) as r,np.load(a.out/f'{backend}_native.npz',allow_pickle=True) as n:
  assert r.files==n.files,(backend,'fields')
  for key in r.files:
   x,y=r[key],n[key];assert x.shape==y.shape and x.dtype==y.dtype,(backend,key,'schema')
   assert np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes(),(backend,key,'values')
  reports.append({'backend':backend,'frames':len(r['qpos']),'fields':len(r.files),'exact':True})
 print(json.dumps(reports[-1]),flush=True)
 (a.out/'report.json').write_text(json.dumps(reports,indent=2)+'\n')
