"""Offline warmed persistent-worker throughput matrix, separate from cold export.

Manifest jobs contain original CLI argv, out, and complete input frame count.
Inputs/caches are immutable. Every worker performs a complete unmeasured warmup;
no renderer, no cache dropping, no new process or JIT in measured job groups.
The unmodified reference establishes per-job golden artifacts first. The manifest
must disclose duplicate motions: throughput copies are not diverse-motion data.
"""
import argparse,concurrent.futures,json,os,queue,shutil,subprocess,threading,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--native',type=Path,required=True);p.add_argument('--python',required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--reference-worker',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--pairs',type=int,default=5);p.add_argument('--clean',action='store_true',help='Wall-only timing without stage profiling or process sampling');a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);manifest=json.loads(a.manifest.read_text());jobs=manifest['jobs']
assert len({str(Path(job['out']).resolve()) for job in jobs})==len(jobs),'Jobs must own distinct outputs'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',UMR_BATCH_PROFILE='1',CUDA_VISIBLE_DEVICES='')
if a.clean:env.pop('UMR_BATCH_PROFILE',None)
def exact(job,index):
 with np.load(a.out/f'golden_{index}.npz',allow_pickle=True) as x,np.load(job['out'],allow_pickle=True) as y:
  assert x.files==y.files,(index,'fields')
  for k in x.files:
   l,r=x[k],y[k];assert l.shape==r.shape and l.dtype==r.dtype,(index,k,'shape/dtype')
   assert np.array_equal(l,r) if l.dtype.hasobject else l.tobytes()==r.tobytes(),(index,k)
  assert len(x['qpos'])==job['frames']
 return {'exact':True,'fields':len(x.files),'frames':job['frames']}
for i,job in enumerate(jobs):
 Path(job['out']).unlink(missing_ok=True)
 with (a.out/f'golden_{i}.log').open('w') as log:
  subprocess.run([a.python,str(a.root/'scripts/retarget_smpl_to_humanoid_surface_vector_batch.py'),*job['argv']],env=env,cwd=a.root,stdout=log,stderr=subprocess.STDOUT,check=True)
 shutil.copyfile(job['out'],a.out/f'golden_{i}.npz')
 print('golden completed',i,flush=True)
class Worker:
 def __init__(self,label,index,directory):
  self.label=label;self.index=index;self.lines=queue.Queue();self.log=(directory/f'{label}_{index}.log').open('w')
  cmd=[a.python,str(a.reference_worker),str(a.root)] if label=='reference' else [str(a.native),'cpu-worker','--root',str(a.root)]
  if a.clean and label=='reference':cmd.append('--clean')
  self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,cwd=a.root,env=env)
  def read():
   for line in self.proc.stdout:
    self.log.write(line);self.log.flush()
    if line.startswith('__UMR_'):self.lines.put(line.rstrip())
   self.lines.put(None)
  self.thread=threading.Thread(target=read,daemon=True);self.thread.start()
 def run(self,index,identity):
  job=jobs[index];request={'id':identity,'argv':job['argv']};start=time.perf_counter()
  self.proc.stdin.write(json.dumps(request)+'\n');self.proc.stdin.flush();profile=None;trajectory=None
  while True:
   line=self.lines.get()
   if line is None:raise RuntimeError(f'{self.label} worker {self.index} exited')
   if line.startswith('__UMR_STAGE_PROFILE__'):profile=json.loads(line.removeprefix('__UMR_STAGE_PROFILE__'))
   if line.startswith('__UMR_TRAJECTORY_SECONDS__'):trajectory=float(line.removeprefix('__UMR_TRAJECTORY_SECONDS__'))
   if line.startswith('__UMR_WORKER_DONE__'):
    done=json.loads(line.removeprefix('__UMR_WORKER_DONE__'));assert done['id']==identity and done['code']==0,done;break
  wall=time.perf_counter()-start
  if a.clean:
   assert profile is None and trajectory is None,'Unexpected profiling output in clean mode'
   return {'worker':self.index,'job':index,'request_wall_seconds':wall}
  assert profile and profile['status']=='ok',profile
  if self.label=='native':trajectory=profile['stages']['trajectory_solve_and_selection']['seconds']
  return {'worker':self.index,'job':index,'request_wall_seconds':wall,'trajectory_seconds':trajectory,'profile':profile}
 def close(self):
  if self.proc.poll() is None:
   self.proc.stdin.close()
   try:self.proc.wait(timeout=20)
   except subprocess.TimeoutExpired:self.proc.terminate();self.proc.wait(timeout=10)
  self.thread.join(timeout=5);self.log.close()
def group(workers,selected,identity):
 # Clear only this group's owned outputs before timing; workers stay warm.
 for i in selected:Path(jobs[i]['out']).unlink(missing_ok=True)
 pending=queue.Queue()
 for i in selected:pending.put(i)
 def consume(worker):
  records=[]
  while True:
   try:i=pending.get_nowait()
   except queue.Empty:return records
   records.append(worker.run(i,f'{identity}_{i}'))
 def stats():
  values={}
  for worker in workers:
   for name in ['smaps_rollup','io']:
    for line in Path(f'/proc/{worker.proc.pid}/{name}').read_text().splitlines():
     if ':' not in line:continue
     k,v=line.split(':',1);v=v.strip().split()[0]
     if v.isdigit():values[k]=values.get(k,0)+int(v)
  return values
 before={} if a.clean else stats();peak=dict(before);stop=threading.Event()
 def sample():
  while not stop.wait(.1):
   for k,v in stats().items():peak[k]=max(peak.get(k,0),v)
 observer=None
 if not a.clean:
  observer=threading.Thread(target=sample,daemon=True);observer.start()
 start=time.perf_counter()
 try:
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(workers)) as pool:parts=list(pool.map(consume,workers))
  wall=time.perf_counter()-start
 finally:
  stop.set()
  if observer is not None:observer.join()
 after={} if a.clean else stats()
 records=sorted([x for part in parts for x in part],key=lambda x:x['job'])
 for x in records:x['parity']=exact(jobs[x['job']],x['job'])
 if a.clean:return {'wall_seconds':wall,'frames':sum(jobs[i]['frames'] for i in selected),'jobs':records}
 return {'wall_seconds':wall,'frames':sum(jobs[i]['frames'] for i in selected),'jobs':records,'aggregate_trajectory_seconds':sum(x['trajectory_seconds'] for x in records),'memory_peak_kib':{k:peak.get(k,0) for k in ['Rss','Pss']},'io_delta':{k:after.get(k,0)-before.get(k,0) for k in ['rchar','wchar','read_bytes','write_bytes']}}
report={'measurement_mode':'clean_wall_only' if a.clean else 'observed','protocol':'full warm persistent CPU consumer matrix; immutable precomputed source cache; initialization and golden runs excluded; no rendering','manifest':manifest,'cases':[]}
for count in sorted(set([1,len(jobs)])):
 for requested in ([1] if count==1 else [1,2,4]):
  active=min(requested,count);directory=a.out/f'jobs{count}_workers{requested}';directory.mkdir()
  case={'jobs':count,'requested_workers':requested,'active_workers':active,'initialization':{},'trials':[]};sessions={}
  try:
   for label in ['reference','native']:
    for job in jobs[:active]:Path(job['out']).unlink(missing_ok=True)
    start=time.perf_counter();workers=sessions[label]=[Worker(label,i,directory) for i in range(active)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=active) as pool:
     warm=list(pool.map(lambda item:item[1].run(item[0],f'warmup_{item[0]}'),enumerate(workers)))
    total=time.perf_counter()-start
    for record in warm:record['parity']=exact(jobs[record['job']],record['job'])
    case['initialization'][label]={'startup_and_complete_warmups_seconds':total,'jobs':warm}
   for pair in range(a.pairs):
    order=['reference','native'] if pair%2==0 else ['native','reference'];trial={'pair':pair,'order':order}
    for label in order:
     trial[label]=group(sessions[label],list(range(count)),f'pair_{pair}')
     print(json.dumps({'jobs':count,'requested_workers':requested,'pair':pair,'implementation':label,'wall_seconds':trial[label]['wall_seconds'],'frames':trial[label]['frames']}),flush=True)
    case['trials'].append(trial);(directory/'report.json').write_text(json.dumps(case,indent=2)+'\n')
  finally:
   for workers in sessions.values():
    for w in workers:w.close()
  report['cases'].append(case);(a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
