"""Offline fixed/hinge/spherical MJCF and small-angle FK differential fixtures."""
import json,pickle,subprocess,sys
from pathlib import Path
import numpy as np
import torch
root,binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import character_surface_retarget_common as ref
torch.set_num_threads(1)
xml='''<mujoco><default><default class="body"><joint type="hinge"/></default></default><worldbody>
<body name="pelvis" pos="4 5 6" quat="2 .1 .2 .3"><freejoint/>
<body name="fixed" pos=".1 -.2 .3" quat="1 .2 -.3 .4">
<body name="hinge" pos=".4 .5 .6"><joint name="hinge" axis="2 1 -3" pos="0 0 0"/>
<body name="sphere" pos="-.6 .8 .2" quat=".4 .3 -.1 .7">
<joint name="sphere_x" axis="1 0 0"/><joint name="sphere_y" axis="0 1 0"/><joint name="sphere_z" axis="0 0 1"/>
</body></body></body></body><body name="ignored_second_root"/></worldbody></mujoco>'''
rng=np.random.default_rng(4127)
frames=rng.normal(size=(67,10)).astype(np.float32)
for i,angle in enumerate([0,1e-7,1e-5,np.nextafter(np.float32(1e-5),np.float32(np.inf)),2e-5,np.pi,2*np.pi]):
 frames[i,3:6]=[angle,0,0];frames[i,7:10]=[0,angle,0]
motion=out/'motion.pkl';motion.write_bytes(pickle.dumps({'frames':frames,'fps':60,'loop_mode':1},protocol=4))
cases={'all_joints':xml,'explicit_types':xml.replace('name="hinge" axis','name="hinge" type="hinge" axis'),'zero_axis':xml.replace('axis="2 1 -3"','axis="0 0 0"'),'zero_quat':xml.replace('quat="1 .2 -.3 .4"','quat="0 0 0 0"'),'joint_offset':xml.replace('pos="0 0 0"','pos="0 .1 0"'),'unsupported_slide':xml.replace('name="hinge" axis','name="hinge" type="slide" axis'),'two_joints':xml.replace('<joint name="sphere_z" axis="0 0 1"/>',''),'wrong_default':xml.replace('type="hinge"','type="ball"')}
reports=[]
for name,body in cases.items():
 file=out/(name+'.xml');file.write_text(body)
 try:
  expected=ref.motion_body_transforms({'frames':frames},np.arange(len(frames),dtype=np.int32),file)
  expected['body_matrix']=ref.quat_xyzw_to_matrix(expected['body_rot_xyzw']);error=None
 except Exception as e:error=type(e).__name__
 result=out/(name+'.npz')
 proc=subprocess.run([str(binary),str(root),str(motion),str(file),str(result)],capture_output=True,text=True)
 if error:
  assert proc.returncode!=0,(name,error,proc.stdout)
 else:
  assert proc.returncode==0,(name,proc.stderr)
  with np.load(result,allow_pickle=True) as data:
   for key,x in expected.items():
    x=np.asarray(x);y=data[key]
    if x.dtype.kind in 'OU':assert x.tolist()==y.tolist(),(name,key)
    else:assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(name,key,np.nanmax(np.abs(x-y)))
 reports.append({'fixture':name,'frames':len(frames),'reference_error':error,'exact' if not error else 'both_rejected':True})
(out/'report.json').write_text(json.dumps(reports,indent=2)+'\n');print(json.dumps(reports),flush=True)
