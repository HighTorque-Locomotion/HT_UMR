"""Offline full uncached streaming oracle; output paths are identical in both runs."""
import json,subprocess,sys,shutil
from pathlib import Path
import numpy as np
binary,scripts,config,work=sys.argv[1:]
r=Path(scripts).parent;w=Path(work);w.mkdir(parents=True,exist_ok=False);c=config
b=binary;d=json.loads(subprocess.check_output([b,'inspect-pipeline','--root',str(r),'--config',c]));a=d['retarget_argv'];a[a.index('--out')+1]=str(w/'oracle.npz')
with (w/'oracle.log').open('w') as log:subprocess.run([sys.executable,str(Path(__file__).with_name('capture_trajectory.py')),str(r/'scripts'),str(w/'trace_oracle'),*a],stdout=log,stderr=subprocess.STDOUT,check=True)
shutil.copyfile(w/'oracle.npz',w/'reference_preserved.npz')
with (w/'native.log').open('w') as log:subprocess.run([b,'retarget-batch','--root',str(r),*a,'--trajectory-trace',str(w/'trace_native.npz')],stdout=log,stderr=subprocess.STDOUT,check=True)
report={}
for x,y,label in [(w/'reference_preserved.npz',w/'oracle.npz','result'),(w/'trace_oracle/directional.npz',w/'trace_native.npz','directional')]:
 x=np.load(x,allow_pickle=True);y=np.load(y,allow_pickle=True)
 for k in x.files:
  assert x[k].dtype==y[k].dtype and x[k].shape==y[k].shape,(label,k)
  assert (np.array_equal(x[k],y[k]) if x[k].dtype.hasobject else x[k].tobytes()==y[k].tobytes()),(label,k)
 report[label]=x.files
report['exact']=True;(w/'parity.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
