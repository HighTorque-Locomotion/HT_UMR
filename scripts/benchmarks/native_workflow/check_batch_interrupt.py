"""Parent-only SIGINT lifecycle oracle in an isolated process group."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
binary,scripts,base,work,mode=sys.argv[1:];w=Path(work);w.mkdir(parents=True,exist_ok=False);sys.path.insert(0,scripts)
import humanoid_retarget_pipeline as p
cfg=p.load_config(Path(base));inputs=w/'inputs';inputs.mkdir()
for name in ['one','two','three']:(inputs/f'{name}.npz').symlink_to(Path(cfg['motion']['data']))
# Use regular files with distinct identities; discovery resolves symlinks and deduplicates.
for f in inputs.iterdir():
 source=f.resolve();f.unlink();os.link(source,f)
config=w/'config.json';config.write_text(json.dumps(p._clean_config(cfg)))
batch={'batch':{'motion_folder':str(inputs),'output_root':str(w/'output'),'temp_config_root':str(w/'configs'),'workers':1,'retarget_gpus':'0','persistent_workers':True,'progress_bars':False,'max_inflight_tasks':1},'retarget':{'decoupled_source_preprocess':True,'source_feature_cache_format':'npy','source_feature_workers_per_gpu':1,'source_feature_cache_root':str(w/'cache'),'stream_chunk_frames':300},'motion':{'max_frames':0}}
batchfile=w/'batch.json';batchfile.write_text(json.dumps(batch));args=['--config',str(config),'--batch-config',str(batchfile)]
command=([binary,'batch','--root',str(p.ROOT)] if mode=='native' else [sys.executable,str(Path(scripts)/'humanoid_retarget_pipeline_batch.py')])+args
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
with (w/'run.log').open('w') as log:
 process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  deadline=time.monotonic()+180
  while not list((w/'cache').glob('*.npycache')):
   assert process.poll() is None,'Batch exited before publishing cache'
   assert time.monotonic()<deadline,'No cache publication'
   time.sleep(.01)
  os.kill(process.pid,signal.SIGINT);code=process.wait(timeout=120)
  rows=subprocess.check_output(['ps','-eo','pid,pgid,stat'],text=True).splitlines()[1:]
  active=[line.strip() for line in rows if len(line.split())>=3 and int(line.split()[1])==process.pid and not line.split()[2].startswith('Z')]
  remaining=list((w/'cache').iterdir());outputs=list((w/'output').rglob('*.npz'));summaries=list((w/'output').rglob('batch_summary.json'))
  report=dict(mode=mode,exit_code=code,active_children=active,remaining_cache=[str(x) for x in remaining],completed_outputs=len(outputs),summary_published=bool(summaries))
  (w/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
  assert code==-signal.SIGINT and not active and not remaining and len(outputs)<3 and not summaries
 finally:
  try:os.killpg(process.pid,signal.SIGKILL)
  except ProcessLookupError:pass
  process.wait()
