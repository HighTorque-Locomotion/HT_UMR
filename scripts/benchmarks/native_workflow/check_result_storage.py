import sys,tempfile,subprocess,json,os,stat
from pathlib import Path
import numpy as np
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)/'result.npz'
 subprocess.run([sys.argv[1],str(p)],check=True,preexec_fn=lambda:os.umask(0o027));assert stat.S_IMODE(p.stat().st_mode)==0o640
 for mode in [0o600,0o664]:
  p.chmod(mode);subprocess.run([sys.argv[1],str(p)],check=True);assert stat.S_IMODE(p.stat().st_mode)==mode
 with np.load(p,allow_pickle=True) as a:assert a['names'].dtype==object and a['names'].tolist()==['left_hip','right_hip','中文关节','']
 for kind in ['symlink','hardlink']:
  target=Path(tmp)/(kind+'_target.npz');link=Path(tmp)/(kind+'_out.npz')
  np.savez(target,old=np.array([7]));before=target.stat().st_ino
  if kind=='symlink':link.symlink_to(target.name)
  else:os.link(target,link)
  subprocess.run([sys.argv[1],str(link)],check=True)
  assert target.stat().st_ino==before
  assert link.is_symlink()==(kind=='symlink')
  with np.load(target,allow_pickle=True) as a:assert a['names'].tolist()==['left_hip','right_hip','中文关节','']
  assert link.stat().st_ino==target.stat().st_ino
print(json.dumps(dict(exact=True,cases=5)))
