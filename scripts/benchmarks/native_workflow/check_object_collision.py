"""Augmented MJCF, geometry selection and exact contact rows."""
import sys,subprocess,tempfile,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np,mujoco
binary,repo=sys.argv[1:];sys.path.insert(0,str(Path(repo)/'scripts'))
from retarget_smpl_to_humanoid_surface_vector import build_robot_object_penetration_cache,compute_robot_object_penetration_rows
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp)
 (p/'robot.xml').write_text('<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/><body name="robot" pos="0 0 .5"><freejoint/><geom name="torso" type="box" size=".2 .15 .3"/><body name="arm" pos=".2 0 .1"><joint type="hinge" axis="0 1 0"/><geom name="armgeom" type="capsule" size=".08 .2"/></body></body></worldbody></mujoco>')
 (p/'object.xml').write_text('<mujoco><worldbody><body name="object"><geom type="box" size=".15 .2 .25" group="3"/><geom type="sphere" size=".3" group="2" contype="0" conaffinity="0"/></body></worldbody></mujoco>')
 m=mujoco.MjModel.from_xml_path(str(p/'robot.xml'));args=SimpleNamespace(robot_object_hard_constraint=True,robot_object_penetration_soft_cost=2.,robot_object_margin=.01,robot_object_threshold=.25,robot_object_hard_slack=True,robot_object_hard_slack_cost=1.,robot_object_max_pairs=3)
 c=build_robot_object_penetration_cache(p/'robot.xml',dict(path=p/'object.xml',retarget_mesh_scale=.789123),m,args)
 q=np.repeat(m.qpos0[None],4,axis=0);q[:,7]=[0,.3,-.7,.5];poses=np.array([[.4,0,.5,1,0,0,0],[.2,0,.5,1,0,0,0],[1,1,.5,1,0,0,0],[.3,.1,.5,.9238795325,0,0,.3826834324]],np.float64)
 expected=dict(robot_geoms=c['robot_geom_ids'],object_geoms=c['object_geom_ids'],qadr=np.asarray(c['object_qadr']))
 for i in range(4):
  j,d=compute_robot_object_penetration_rows(q[i],poses[i],c,.01,.25,3);expected['jac'+str(i)]=np.asarray(j,dtype=np.float64).reshape(-1,m.nv);expected['dist'+str(i)]=np.asarray(d,dtype=np.float64)
 np.savez(p/'in.npz',qpos=q,poses=poses);subprocess.run([binary,str(p/'robot.xml'),str(p/'object.xml'),str(p/'in.npz'),str(p/'out.npz'),str(p/'labels')],check=True)
 with np.load(p/'out.npz') as a:
  for k,x in expected.items():
   y=a[k];assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(k,x,y)
 assert (p/'labels').read_text().splitlines()==c['labels']
 print(json.dumps(dict(exact=True,frames=4,fields=len(expected))))
