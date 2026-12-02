"""Batch atomic result publication vs original write_result, including links and errors."""
import json,os,stat,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
binary,scripts,fault_library=sys.argv[1:];sys.path.insert(0,scripts)
from batch_observability import write_result
payload=dict(qpos=np.arange(1,7,dtype=np.float32).reshape(2,3),frame_ids=np.array([0,1],np.int32),names=np.array(['robot'],object))
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);count=0
 for kind in ['new','existing','readonly','symlink','hardlink','dangling','directory','failed_write']:
  outcomes=[]
  for mode in ['original','native']:
   w=root/(kind+'_'+mode);w.mkdir();p=w/'atomic.npz';target=w/'target.npz';before=None
   if kind in ('existing','readonly','failed_write'):
    p.write_bytes(b'original');p.chmod(0o444 if kind=='readonly' else 0o640);before=p.read_bytes()
   elif kind in ('symlink','hardlink'):
    target.write_bytes(b'original');target.chmod(0o640);before=target.read_bytes()
    if kind=='symlink':p.symlink_to(target.name)
    else:os.link(target,p)
   elif kind=='dangling':p.symlink_to(target.name)
   elif kind=='directory':p.mkdir()
   success=True
   if mode=='original':
    old=os.umask(0o027)
    original=np.savez_compressed
    if kind=='failed_write':
     def fail(handle,**kw):handle.write(b'partial');raise OSError(28,'No space left on device')
     np.savez_compressed=fail
    try:write_result(p,payload)
    except OSError:success=False
    finally:np.savez_compressed=original;os.umask(old)
   else:
    env=dict(os.environ)
    if kind=='failed_write':env.update(LD_PRELOAD=fault_library,UMR_TEST_FAIL_FILE='.atomic.npz.')
    run=subprocess.run([binary,str(p)],env=env,preexec_fn=lambda:os.umask(0o027),capture_output=True);success=run.returncode==0
   result=dict(success=success,symlink=p.is_symlink(),directory=p.is_dir(),mode=stat.S_IMODE(p.stat().st_mode) if p.exists() else None,target_unchanged=target.read_bytes()==before if target.exists() else None,temporary_files=[f.name for f in w.glob('.atomic.npz.*')])
   if success:
    with np.load(p,allow_pickle=True) as data:
     for k in payload:assert np.array_equal(data[k],payload[k]),(kind,mode,k)
   elif kind=='failed_write':assert p.read_bytes()==before
   outcomes.append(result)
  assert outcomes[0]==outcomes[1],(kind,outcomes)
  assert not outcomes[0]['temporary_files'];count+=1
 print(json.dumps(dict(exact=True,cases=count,atomic_replacement=True,links_permissions_and_failed_writes=True)))
