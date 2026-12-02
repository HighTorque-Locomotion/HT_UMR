"""Offline four-backend benchmark. Coarse solve+selection+filter timers only."""
import argparse, hashlib, json, os, queue, shutil, statistics, subprocess, threading, time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for x in ('root','native','worker','python','config','slots','out','acceleration-scripts'):p.add_argument('--'+x,required=True)
p.add_argument('--rounds',type=int,default=5)
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
env=dict(os.environ)
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):env[k]='1'
for k in ('UMR_BATCH_PROFILE','HUMANOID_BATCH_PROGRESS'):env.pop(k,None)
result=out/'result.npz'
cli=['--config',a.config,'--slots',a.slots,'--out',str(result)]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compare(x,y,export_path=False):
 with np.load(x,allow_pickle=True) as r,np.load(y,allow_pickle=True) as n:
  assert set(r.files)==set(n.files)
  diffs={}
  for k in r.files:
   u,v=r[k],n[k]
   if export_path and k=='robot_xml':
    assert u.shape==v.shape and sha(str(u.item()))==sha(str(v.item())), 'Generated XML content differs'
    continue
   assert u.dtype==v.dtype and u.shape==v.shape,k
   exact=np.array_equal(u,v) if u.dtype.hasobject else u.tobytes()==v.tobytes()
   if not exact:
    d={'different_elements':int(np.count_nonzero(u!=v))}
    if np.issubdtype(u.dtype,np.number):d['max_abs']=float(np.max(np.abs(u.astype(float)-v.astype(float))))
    diffs[k]=d
  return {'exact':not diffs,'fields':len(r.files),'frames':len(r['qpos']),'differences':diffs}
class Worker:
 def __init__(self,name,cmd):
  self.name=name;self.q=queue.Queue();self.log=(out/(name+'.log')).open('w');start=time.perf_counter()
  self.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,cwd=a.root,env=env)
  def read():
   for line in self.p.stdout:
    self.log.write(line);self.log.flush()
    if line.startswith('__UMR_'):self.q.put(line.strip())
   self.q.put(None)
  self.thread=threading.Thread(target=read,daemon=True);self.thread.start()
  while True:
   line=self.q.get()
   if line is None:raise RuntimeError(name+' startup failed')
   if line.startswith('__UMR_BENCH_READY__'):break
  self.startup=time.perf_counter()-start
 def run(self,label):
  start=time.perf_counter();self.p.stdin.write(json.dumps({'id':label,'argv':cli})+'\n');self.p.stdin.flush();pure=None
  while True:
   line=self.q.get()
   if line is None:raise RuntimeError(self.name+' died')
   if line.startswith('__UMR_PURE__'):
    pure=float(line.removeprefix('__UMR_PURE__'));pure_end_wall=time.perf_counter()-start
   if line.startswith('__UMR_BENCH_DONE__'):
    data=json.loads(line.removeprefix('__UMR_BENCH_DONE__'));break
  data['request_wall_seconds']=time.perf_counter()-start
  assert data['code']==0,data
  assert pure is not None, 'Missing coarse timing marker'
  assert pure is not None and pure>0,data
  data['prepare_and_pure_wall_seconds']=pure_end_wall
  data['pure_seconds']=pure;data['mean_frame_ms']=pure/3945*1000
  if label=='warmup':shutil.copyfile(result,out/(self.name+'_golden.npz'))
  data['repeat_parity']=compare(out/(self.name+'_golden.npz'),result)
  assert data['repeat_parity']['exact'],data
  data['vs_python']=compare(out/'python_golden.npz',result)
  if self.name=='python':
   data['independent_original']=compare(Path(a.config).parent/'uninstrumented_golden.npz',result,export_path=True)
   data['independent_original']['metadata_rule']='robot_xml path depends on output basename; generated XML file hashes must match; all other fields byte-exact'
   assert data['independent_original']['exact'],data
  if self.name in ('python','full_native'):assert data['vs_python']['exact'],data
  assert data['vs_python']['frames']==3945
  print(json.dumps({'backend':self.name,'trial':label,**data}),flush=True)
  return data
 def close(self):
  self.p.stdin.close()
  try:self.p.wait(timeout=15)
  except subprocess.TimeoutExpired:self.p.terminate();self.p.wait()
  self.thread.join();self.log.close()
names=['python','cpp','cpp_core','full_native'];workers={}
report={'protocol':{'frames':3945,'worker_count':1,'threads':1,'rounds':a.rounds,'warmup':'one full trajectory per persistent process','pure_boundary':'forward solve through direction selection, LQR and finite check; excludes prep/read/save/render','source':'full source preprocessing per request before pure timer; no source cache; stream_chunk_frames=0','initialization':'process startup plus first request through end of full warmup; includes source preprocessing and preparation, excludes save; offline compilation excluded','order':'rotating backend order; only one active request at a time'},'hashes':{x:sha(getattr(a,x)) for x in ('native','worker','config','slots')},'paths':vars(a),'initialization':{},'trials':[]}
def publish():
 for name in names:
  vals=[x['result']['pure_seconds'] for x in report['trials'] if x['backend']==name]
  if vals:report.setdefault('summary',{})[name]={'samples':vals,'median_seconds':statistics.median(vals),'min_seconds':min(vals),'max_seconds':max(vals),'median_frame_ms':statistics.median(vals)/3945*1000}
 (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 for name in names:
  cmd=[a.native,a.root] if name=='full_native' else [a.python,a.worker,a.root,{'python':'native','cpp':'cpp','cpp_core':'cpp_core'}[name],a.acceleration_scripts]
  w=workers[name]=Worker(name,cmd);warm=w.run('warmup')
  report['initialization'][name]={'process_to_ready_seconds':w.startup,'first_request':warm,'total_seconds':w.startup+warm['prepare_and_pure_wall_seconds']};publish()
 for i in range(a.rounds):
  for name in names[i%4:]+names[:i%4]:
   report['trials'].append({'round':i+1,'backend':name,'result':workers[name].run(str(i+1))});publish()
finally:
 for w in workers.values():w.close()
