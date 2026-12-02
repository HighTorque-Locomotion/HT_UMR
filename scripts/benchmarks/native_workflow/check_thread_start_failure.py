"""Inject pthread EAGAIN after earlier workers start; require clean non-abort exit."""
import json,os,subprocess,sys
from pathlib import Path
binary,root,fixture,library=sys.argv[1:];fixture=Path(fixture)
for fail in [1,2,3]:
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LD_PRELOAD=library,UMR_TEST_FAIL_THREAD=str(fail))
 run=subprocess.run([binary,'batch','--root',root,'--config',str(fixture/'config.json'),'--batch-config',str(fixture/'batch.json'),'--dry-run'],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=30)
 assert 'UMR_TEST_THREAD_FAILURE' in run.stdout,(fail,run.stdout)
 assert run.returncode==1,(fail,run.returncode,run.stdout)
 assert 'terminate called' not in run.stdout,(fail,run.stdout)
print(json.dumps(dict(exact=True,injected_thread_failures=3,no_abort=True,no_deadlock=True)))
