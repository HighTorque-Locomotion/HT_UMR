"""Paired original/native batch workflows; same paths, preserved reference files."""
import ast,copy,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
binary,scripts,base,work,kind,workers=sys.argv[1:];w=Path(work);w.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,scripts)
import humanoid_retarget_pipeline as pipeline
cfg=pipeline.load_config(Path(base));source=Path(cfg['motion']['data']);inputs=w/'inputs';inputs.mkdir()
clips=[('first',12),('second',7)]
if int(workers)>=4:clips += [('third',9),('fourth',5)]
elif kind=='failure':clips += [('third',9)]
if source.suffix.lower()=='.bvh':
 assert kind!='failure','BVH malformed-input oracle is separate'
 header,motion=source.read_text().split('MOTION',1)
 lines=motion.strip().splitlines();frame_time=lines[1];rows=lines[2:]
 for name,count in clips:
  assert len(rows)>=count
  (inputs/f'{name}.bvh').write_text(header+'MOTION\nFrames: '+str(count)+'\n'+frame_time+'\n'+'\n'.join(rows[:count])+'\n')
else:
 with np.load(source,allow_pickle=True) as data:
  payload={k:data[k] for k in data.files}
 frames=next(v.shape[0] for k,v in payload.items() if k in ('poses','pose_aa','smpl_pose_axis_angle'))
 for name,count in clips:
  sliced={k:v[:count] if v.ndim>0 and v.shape[0]==frames else v for k,v in payload.items()}
  if kind=='failure' and name=='second':sliced['trans']=np.zeros((count,2),np.float32)
  np.savez(inputs/f'{name}.npz',**sliced)
# Correspondence artifacts remain the already validated shared reference.
config=w/'config.json';config.write_text(json.dumps(pipeline._clean_config(cfg)))
batch={'batch':{'motion_folder':str(inputs),'output_root':str(w/'output'),'temp_config_root':str(w/'configs'),'workers':int(workers),'retarget_cpu_threads':1,'retarget_gpus':'0','persistent_workers':kind in ('npy','failure'),'progress_bars':False},'retarget':{'decoupled_source_preprocess':kind in ('npz','npy','failure'),'source_feature_cache_format':('npy' if kind=='failure' else kind) if kind in ('npz','npy','failure') else 'npz','source_feature_workers_per_gpu':1,'source_feature_cache_root':str(w/'cache'),'stream_chunk_frames':5},'motion':{'max_frames':0}}
batchfile=w/'batch.json';batchfile.write_text(json.dumps(batch));flags=['--config',str(config),'--batch-config',str(batchfile)]
if kind=='dry':flags+=['--dry-run']
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');env.pop('UMR_BATCH_PROFILE',None)
with (w/'original.log').open('w') as log:original_run=subprocess.run([sys.executable,str(Path(scripts)/'humanoid_retarget_pipeline_batch.py'),*flags],env=env,stdout=log,stderr=subprocess.STDOUT,check=kind!='failure')
assert original_run.returncode==(1 if kind=='failure' else 0)
shutil.copytree(w/'output',w/'reference');shutil.rmtree(w/'output')
with (w/'native.log').open('w') as log:native_run=subprocess.run([binary,'batch','--root',str(pipeline.ROOT),*flags],env=env,stdout=log,stderr=subprocess.STDOUT,check=kind!='failure')
assert native_run.returncode==(1 if kind=='failure' else 0)
robot=cfg['robot']['name'];report={}
for ref in (w/'reference'/robot).glob('*.npz'):
 actual=w/'output'/robot/ref.name
 with np.load(ref,allow_pickle=True) as a,np.load(actual,allow_pickle=True) as b:
  assert a.files==b.files,(ref,a.files,b.files)
  for k in a.files:
   assert a[k].dtype==b[k].dtype and a[k].shape==b[k].shape,(ref,k)
   assert (np.array_equal(a[k],b[k]) if a[k].dtype.hasobject else a[k].tobytes()==b[k].tobytes()),(ref,k)
  report[ref.name]=dict(frames=len(a['qpos']),fields=len(a.files))
def stable_summary(file):
 value=json.loads(file.read_text());value.pop('event_log')
 for item in value['results']:
  for k in ('wall_seconds','queue_seconds','cache_bytes'):item.pop(k,None)
  if 'error' in item:
   category,rest=item['error'].split('(',1);item['error']=[category,ast.literal_eval(rest[:-1])]
 return value
assert stable_summary(w/'reference'/robot/'batch_summary.json')==stable_summary(w/'output'/robot/'batch_summary.json'),'summary semantic fields'
assert not any((w/'cache').iterdir()) if (w/'cache').exists() else True,'source cache leak'
before={f.name:(f.read_bytes(),f.stat().st_mtime_ns) for f in (w/'output'/robot).glob('*.npz')}
with (w/'reuse.log').open('w') as log:subprocess.run([binary,'batch','--root',str(pipeline.ROOT),*flags],env=env,stdout=log,stderr=subprocess.STDOUT,check=kind!='failure')
after={f.name:(f.read_bytes(),f.stat().st_mtime_ns) for f in (w/'output'/robot).glob('*.npz')};assert before==after
if kind not in ('dry','failure'):assert not json.loads((w/'output'/robot/'batch_summary.json').read_text())['results']
if kind=='failure':
 results=json.loads((w/'output'/robot/'batch_summary.json').read_text())['results'];assert len(results)==1 and results[0]['status']=='failed' and results[0]['code']==-2
result=dict(exact=True,kind=kind,workers=int(workers),outputs=report,reuse_unchanged=True,cache_clean=True,scope='mixed 12/7 frame integration fixtures, not full trajectory speed')
(w/'parity.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
