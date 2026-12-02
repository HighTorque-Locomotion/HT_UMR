"""Matched full production batch runs with cold source-feature caches.

Uses existing validated correspondence artifacts. Every run creates its actual
feeder/worker processes, reads raw motions, prepares features, retargets, publishes
outputs and cleans caches. Initialization is INCLUDED, unlike warm consumer
microbenchmarks. One pair is an observation only; use >=5 pairs for speed claims.
"""
import argparse,json,os,subprocess,time
from pathlib import Path
import numpy as np
def workload(value):
 try:
  jobs,workers=map(int,value.split(':'))
  if jobs<1 or workers<1:raise ValueError
  return jobs,workers
 except ValueError:raise argparse.ArgumentTypeError('expected positive JOBS:WORKERS')
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--native',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--slots',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--pairs',type=int,default=1);p.add_argument('--description',required=True);p.add_argument('--case',type=workload,action='append',help='Run only selected JOBS:WORKERS cases; repeat to select several');p.add_argument('--clean',action='store_true',help='Wall-only timing without stage profiling');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
import sys
sys.path[:0]=[str(a.root/'scripts'),str(a.root)]
import humanoid_retarget_pipeline as ref
config=ref._clean_config(ref.load_config(a.config));config.setdefault('correspondence',{})['slots']=str(a.slots)
cfg=a.out/'config.json';cfg.write_text(json.dumps(config,indent=2))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',UMR_BATCH_PROFILE='1')
if a.clean:env.pop('UMR_BATCH_PROFILE',None)
report={'measurement_mode':'clean_wall_only' if a.clean else 'observed','protocol':'production batch; existing matched correspondence; cold source-feature cache each run; process startup and full workflow included; no rendering or OS page-cache flush','inputs_description':a.description,'pairs':a.pairs,'cases':[]}
for count,workers in (a.case or [(1,1),(4,1),(4,2),(4,4)]):
 d=a.out/f'jobs{count}_workers{workers}';d.mkdir();outputs=d/'output';cache=d/'cache'
 settings={'batch':{'motion_folder':str(a.inputs),'patterns':['*.npz'],'output_root':str(outputs),'temp_config_root':str(d/'configs'),'workers':workers,'retarget_cpu_threads':1,'retarget_gpus':'0','persistent_workers':True,'progress_bars':False},'retarget':{'decoupled_source_preprocess':True,'source_feature_cache_format':'npy','source_feature_workers_per_gpu':1,'source_feature_cache_root':str(cache),'stream_chunk_frames':300},'motion':{'max_frames':0}}
 bf=d/'batch.json';bf.write_text(json.dumps(settings,indent=2));cli=['--config',str(cfg),'--batch-config',str(bf),'--limit',str(count),'--force-retarget'];case={'jobs':count,'workers':workers,'trials':[]};golden=None
 for pair in range(a.pairs):
  order=['reference','native'] if pair%2==0 else ['native','reference'];trial={'pair':pair,'order':order}
  for label in order:
   assert not cache.exists() or not list(cache.iterdir()),'source-cache leak before run'
   # Owned outputs only; outside timing and without touching inputs/caches.
   for old in outputs.glob('*/*.npz'):old.unlink()
   for old in outputs.glob('*/batch_summary.json'):old.unlink()
   cmd=[sys.executable,str(a.root/'scripts/humanoid_retarget_pipeline_batch.py')] if label=='reference' else [str(a.native),'batch','--root',str(a.root)]
   with (d/f'{label}_{pair}.log').open('w') as log:
    start=time.perf_counter();result=subprocess.run(cmd+cli,env=env,cwd=a.root,stdout=log,stderr=subprocess.STDOUT);wall=time.perf_counter()-start
   assert result.returncode==0,(label,pair,result.returncode)
   assert not cache.exists() or not list(cache.iterdir()),'source-cache leak after run'
   files=sorted(outputs.glob('*/*.npz'));assert len(files)==count,(label,len(files),count)
   values={}
   for f in files:
    with np.load(f,allow_pickle=True) as artifact:
     values[str(f.relative_to(outputs))]={k:artifact[k] for k in artifact.files}
   if golden is None:golden=values
   else:
    assert values.keys()==golden.keys()
    for name,fields in golden.items():
     actual=values[name];assert list(actual)==list(fields),(name,'field order')
     for k,x in fields.items():
      y=actual[k];assert x.shape==y.shape and x.dtype==y.dtype,(name,k,'schema')
      assert np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes(),(name,k,'values')
   summaries={str(f.relative_to(outputs)):json.loads(f.read_text()) for f in outputs.glob('*/batch_summary.json')}
   trial[label]={'wall_seconds':wall,'frames':sum(len(v['qpos']) for v in values.values()),'exact':True,'files':{k:{'frames':len(v['qpos']),'fields':len(v)} for k,v in values.items()},'summaries':summaries,'source_cache_clean':True}
   print(json.dumps({'jobs':count,'workers':workers,'pair':pair,'implementation':label,'wall_seconds':wall,'frames':trial[label]['frames']}),flush=True)
  case['trials'].append(trial);(d/'report.json').write_text(json.dumps(case,indent=2)+'\n')
 # Separate warm output reuse: no force, so no retarget throughput claim.
 before={str(f):(f.stat().st_mtime_ns,f.read_bytes()) for f in outputs.glob('*/*.npz')};case['reuse']={}
 for label in ['reference','native']:
  cmd=[sys.executable,str(a.root/'scripts/humanoid_retarget_pipeline_batch.py')] if label=='reference' else [str(a.native),'batch','--root',str(a.root)]
  with (d/f'{label}_reuse.log').open('w') as log:
   start=time.perf_counter();subprocess.run(cmd+cli[:-1],env=env,cwd=a.root,stdout=log,stderr=subprocess.STDOUT,check=True);wall=time.perf_counter()-start
  after={str(f):(f.stat().st_mtime_ns,f.read_bytes()) for f in outputs.glob('*/*.npz')};assert before==after
  case['reuse'][label]={'wall_seconds':wall,'unchanged':True}
 report['cases'].append(case);(a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
