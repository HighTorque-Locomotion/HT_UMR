"""SOMA BVH Euler to rotation-vector inputs, full trajectories, both finger modes."""
import sys,json,subprocess,tempfile
from pathlib import Path
import numpy as np
binary,repo,definition,*motions=sys.argv[1:];sys.path.insert(0,str(Path(repo)/'scripts'))
from soma_source import load_soma_bvh_motion,_boneseed_bvh_to_soma_inputs
names=json.loads(Path(definition).read_text())['public_rig_derivation']['main_joint_names']
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp);(p/'names.json').write_text(json.dumps(names));cases=[]
 for path in motions:
  raw=load_soma_bvh_motion(path)
  for fingers in [False,True]:
   poses,trans=_boneseed_bvh_to_soma_inputs(raw,np.arange(raw['num_frames']),names,zero_fingers=fingers)
   subprocess.run([binary,path,str(p/'names.json'),str(int(fingers)),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    for k,x in [('poses',poses),('translation',trans)]:
     y=actual[k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(path,fingers,k,np.max(abs(x-y)),np.count_nonzero(x!=y))
   cases.append(dict(path=path,frames=len(poses),zero_fingers=fingers))
print(json.dumps(dict(exact=True,cases=cases)))
