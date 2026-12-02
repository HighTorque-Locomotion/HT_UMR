"""Five paired full-motion timings with persistent, fully warmed runtimes.

Offline harness only. Verification/copies are outside timed intervals. Baseline
is executed uninstrumented before timer insertion is accepted. No rendering,
tracing, cache dropping, shortened motions, or solver-setting changes.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--native',type=Path,required=True)
p.add_argument('--reference-worker',type=Path,required=True)
p.add_argument('--python',required=True)
p.add_argument('--config',type=Path,required=True)
p.add_argument('--prepared',type=Path)
p.add_argument('--slots',type=Path)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--pairs',type=int,default=5)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
config=json.loads(a.config.read_text())
result=a.out/'result.npz'
config['retarget']['out']=str(result)
config_path=a.out/'config.json'
config_path.write_text(json.dumps(config,indent=2)+'\n')
cli=['--config',str(config_path),'--out',str(result)]
if a.prepared:cli+=['--slots',str(a.prepared/'constrained_slots.npz')]
elif a.slots:cli+=['--slots',str(a.slots)]
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',UMR_BATCH_PROFILE='1')

def exact(reference,candidate):
    with np.load(reference,allow_pickle=True) as r,np.load(candidate,allow_pickle=True) as n:
        assert r.files==n.files,(r.files,n.files)
        for key in r.files:
            x,y=r[key],n[key]
            assert x.dtype==y.dtype and x.shape==y.shape,key
            assert np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes(),key
        return {'exact':True,'fields':len(r.files),'frames':len(r['qpos'])}

def proc_stats(pid):
    data={}
    for name in ['smaps_rollup','io']:
        try:
            for line in Path(f'/proc/{pid}/{name}').read_text().splitlines():
                if ':' not in line:continue
                key,value=line.split(':',1)
                value=value.strip().split()[0]
                if value.isdigit():data[key]=int(value)
        except (FileNotFoundError,ProcessLookupError):pass
    return data

class Worker:
    def __init__(self,name,cmd):
        self.name=name
        self.log=(a.out/f'{name}.log').open('w')
        self.lines=queue.Queue()
        self.start=time.perf_counter()
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,cwd=a.root,bufsize=1)
        def read():
            for line in self.proc.stdout:
                self.log.write(line);self.log.flush()
                if line.startswith('__UMR_'):self.lines.put(line.rstrip())
            self.lines.put(None)
        self.thread=threading.Thread(target=read,daemon=True);self.thread.start()
        while True:
            line=self.lines.get()
            if line is None:raise RuntimeError(f'{name} exited during startup; see log')
            if line=='__UMR_BENCH_READY__':break
        self.startup=time.perf_counter()-self.start
    def run(self,identity):
        extra={}
        if a.prepared:
            extra={'local_region_prepared':str(a.prepared),'local_region_audit_dir':str(a.out/f'audit_{self.name}_{identity}')}
        req={'id':identity,'argv':cli,'extra':extra}
        before=proc_stats(self.proc.pid);peak=dict(before);stop=threading.Event()
        def sample():
            while not stop.wait(.05):
                for k,v in proc_stats(self.proc.pid).items():peak[k]=max(peak.get(k,0),v)
        sampler=threading.Thread(target=sample,daemon=True);sampler.start()
        start=time.perf_counter()
        self.proc.stdin.write(json.dumps(req)+'\n');self.proc.stdin.flush()
        profile=None
        try:
            while True:
                line=self.lines.get()
                if line is None:raise RuntimeError(f'{self.name} worker exited')
                if line.startswith('__UMR_STAGE_PROFILE__'):profile=json.loads(line.removeprefix('__UMR_STAGE_PROFILE__'))
                if line.startswith('__UMR_BENCH_DONE__'):
                    report=json.loads(line.removeprefix('__UMR_BENCH_DONE__'));break
        finally:
            stop.set();sampler.join()
        report['request_wall_seconds']=time.perf_counter()-start
        assert report['code']==0,report
        after=proc_stats(self.proc.pid)
        report['memory_peak_kib']={k:peak.get(k,0) for k in ['Rss','Pss']}
        report['io_delta']={k:after.get(k,0)-before.get(k,0) for k in ['rchar','wchar','read_bytes','write_bytes']}
        if profile:report['native_profile']=profile
        report['parity']=exact(a.out/'golden.npz',result)
        print(json.dumps({'implementation':self.name,**report}),flush=True)
        return report
    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:self.proc.terminate();self.proc.wait(timeout=10)
        self.thread.join(timeout=5);self.log.close()

# A fresh unmodified reference execution establishes exact instrumentation parity.
if a.prepared:
    command=[a.python,str(a.root/'scripts/local_regions/retarget.py'),'--config',str(config_path),'--prepared',str(a.prepared),'--audit-dir',str(a.out/'audit_golden'),'--backend','native']
else:command=[a.python,str(a.root/'scripts/retarget_smpl_to_humanoid_surface_vector.py'),*cli]
with (a.out/'golden.log').open('w') as log:
    subprocess.run(command,env=env,cwd=a.root,stdout=log,stderr=subprocess.STDOUT,check=True)
shutil.copyfile(result,a.out/'golden.npz')
print('Uninstrumented full reference completed',flush=True)
workers={};report={'protocol':'full warm persistent processes; five alternating pairs; no rendering','config':str(config_path),'initialization':{},'trials':[]}
try:
    for name,cmd in [('reference',[a.python,str(a.reference_worker),str(a.root),str(a.prepared) if a.prepared else '-',str(config_path)]),('native',[str(a.native),str(a.root)])]:
        worker=workers[name]=Worker(name,cmd)
        warm=worker.run('warmup')
        report['initialization'][name]={'process_to_ready_seconds':worker.startup,'full_warmup':warm,'total_seconds':worker.startup+warm['request_wall_seconds']}
    for i in range(a.pairs):
        trial={'pair':i,'order':['reference','native'] if i%2==0 else ['native','reference']}
        for name in trial['order']:trial[name]=workers[name].run(f'pair_{i}')
        report['trials'].append(trial)
        (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
finally:
    for worker in workers.values():worker.close()
