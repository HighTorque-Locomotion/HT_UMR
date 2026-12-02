"""Offline BoneSeed path/shape/template identity parity on synthetic layouts."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
binary,scripts,usd=sys.argv[1:];sys.path.insert(0,scripts)
import soma_source
text='''HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT LeftHandIndex1
 {
  OFFSET 0 1 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  End Site
  {
   OFFSET 0 1 0
  }
 }
}
MOTION
Frames: 1
Frame Time: 0.0333333
1 2 3 4 5 6 7 8 9
'''
count=0
with tempfile.TemporaryDirectory() as tmp:
 w=Path(tmp)
 for variant in ['motions','motions_proportional','motions_uniform','unlabelled']:
  for actor in ['A021','unknown']:
   for base in [False,True]:
    root=w/(variant+'_'+actor+str(base));motion=root/variant/'bvh'/('move_'+actor+'.bvh');motion.parent.mkdir(parents=True);motion.write_text(text)
    assets=root/'soma_assets';assets.mkdir();np.savez(assets/'SOMA_neutral.npz',test=np.array([1]))
    shape=root/'shapes'/('soma_uniform_fit_mhr_params' if variant=='motions_uniform' else 'soma_proportion_fit_mhr_params');shape.mkdir(parents=True)
    np.savez(shape/'A021.npz',test=np.array([1]))
    if base:np.savez(shape/'soma_base_fit_mhr_params.npz',test=np.array([2]))
    reference=soma_source.load_soma_bvh_motion(motion,usd)
    subprocess.run([binary,'bvh',str(motion),usd,str(w/'arrays.npz'),str(w/'metadata.json')],check=True)
    metadata=json.loads((w/'metadata.json').read_text())
    assert metadata=={k:v for k,v in reference.items() if not isinstance(v,np.ndarray)},(variant,actor,base,metadata,reference)
    count+=1
print(json.dumps(dict(exact=True,cases=count)))
