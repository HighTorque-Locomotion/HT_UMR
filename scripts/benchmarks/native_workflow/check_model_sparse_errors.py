"""Malformed sparse model state must fail without invalid native memory access."""
import sys,pickle,json,subprocess
from pathlib import Path
import numpy as np
from scipy import sparse
binary,directory=map(Path,sys.argv[1:]);directory.mkdir(parents=True,exist_ok=False)
np.savez(directory/'input.npz',betas=np.zeros((1,10),np.float32),pose=np.zeros((1,66),np.float32),trans=np.zeros((1,3),np.float32))
reports=[]
for layout in ['csr','csc']:
 for kind in ['missing_shape','missing_data','missing_indices','missing_indptr','short_indptr','negative_pointer','reversed_pointer','long_pointer','negative_index','large_index']:
  m=getattr(sparse,layout+'_matrix')(np.eye(3))
  if kind.startswith('missing_'):del m.__dict__[{'shape':'_shape'}.get(kind[8:],kind[8:])]
  elif kind=='short_indptr':m.indptr=m.indptr[:2]
  elif kind=='negative_pointer':m.indptr[1]=-1
  elif kind=='reversed_pointer':m.indptr[2]=0
  elif kind=='long_pointer':m.indptr[-1]=99
  elif kind=='negative_index':m.indices[0]=-1
  else:m.indices[0]=99
  p=directory/(layout+'_'+kind+'.pkl');p.write_bytes(pickle.dumps({'J_regressor':m},protocol=4))
  output=p.with_suffix('.npz');proc=subprocess.run([str(binary),str(p),str(directory/'input.npz'),str(output),'cpu','smpl'],capture_output=True,text=True)
  assert proc.returncode==1 and 'Invalid sparse model' in proc.stderr and not output.exists(),(layout,kind,proc.returncode,proc.stderr)
  reports.append(dict(layout=layout,case=kind,controlled_error=True));print(json.dumps(reports[-1]),flush=True)
(directory/'report.json').write_text(json.dumps(reports,indent=2))
