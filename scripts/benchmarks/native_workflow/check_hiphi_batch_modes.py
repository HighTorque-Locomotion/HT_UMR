"""Offline HiPHI batch stage/failure/dry-run compatibility on an existing fixture."""
import json,sys,subprocess,hashlib
from pathlib import Path
binary,repo,directory=sys.argv[1:];p=Path(directory);summary=p/'out'/'unitree_g1'/'batch_summary.json'
args=['--config',str(p/'config.json'),'--defaults',str(p/'defaults.json'),'--batch-config',str(p/'batch.json')]
prefixes=([sys.executable,str(Path(repo)/'scripts/humanoid_retarget_pipeline_hiphi_batch.py')],[binary,'hiphi-batch','--root',repo])
for mode in ('object-only','correspondence-only','missing-object','dry-run'):
 extra=['--'+mode] if mode in ('object-only','correspondence-only','dry-run') else ['--force-object-preprocess']
 mesh=p/'object_meshes'/'chair.obj'
 if mode=='missing-object':mesh.rename(mesh.with_suffix('.held'))
 before=summary.read_bytes();outputs=[]
 try:
  for index,prefix in enumerate(prefixes):
   r=subprocess.run(prefix+args+extra,capture_output=True,text=True,timeout=120)
   assert (r.returncode!=0)==(mode=='missing-object'),(mode,index,r.stdout,r.stderr)
   if mode=='dry-run':assert summary.read_bytes()==before
   else:outputs.append(json.loads(summary.read_text()))
  if outputs:
   a,b=outputs
   assert a.keys()==b.keys(),(mode,a.keys(),b.keys())
   for k in a:
    if k!='objects':assert a[k]==b[k],(mode,k)
   for x,y in zip(a['objects'],b['objects']):
    for k in ('status','object','mesh'):assert x[k]==y[k],(mode,k)
    if mode=='missing-object':assert x['code']==y['code']==1
  print(json.dumps(dict(mode=mode,compatible=True)),flush=True)
 finally:
  if mode=='missing-object':mesh.with_suffix('.held').rename(mesh)
