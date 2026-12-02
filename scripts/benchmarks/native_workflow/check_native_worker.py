"""Failure isolation, ordered task replies and repeated CPU worker output oracle."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
binary,root,fixture=sys.argv[1:];fixture=Path(fixture)
description=json.loads(subprocess.check_output([binary,'inspect-pipeline','--root',root,'--config',str(fixture/'config.json')]))
argv=description['retarget_argv']
# Use the existing frozen feature cache to make this an exclusively CPU consumer.
cache=fixture/'oracle_cache.npz';assert cache.exists()
argv+=['--source-feature-cache',str(cache)]
output=fixture/'worker_result.npz';argv[argv.index('--out')+1]=str(output)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
proc=subprocess.Popen([binary,'cpu-worker','--root',root],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
for identity,args,code in [(9,None,1),(11,['--bad-option'],2),(12,argv,0),(13,argv,0)]:
 proc.stdin.write(json.dumps(dict(id=identity,argv=args))+'\n');proc.stdin.flush()
 for line in proc.stdout:
  if line.startswith('__UMR_WORKER_DONE__'):
   actual=json.loads(line.removeprefix('__UMR_WORKER_DONE__'));assert actual==dict(id=identity,code=code),actual;break
 else:raise AssertionError('Worker exited without task completion')
 if code==0:
  current=np.load(output)['qpos'].tobytes()
  if identity==12:previous=current
  else:assert current==previous
proc.stdin.close();assert proc.wait()==0
assert np.load(fixture/'cached_oracle.npz')['qpos'].tobytes()==previous
print(json.dumps(dict(exact=True,tasks=4,recover_after_task_error=True,repeated_output_exact=True)))
