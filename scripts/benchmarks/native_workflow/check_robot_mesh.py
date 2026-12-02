import sys,tempfile,subprocess,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco
sys.path.insert(0,sys.argv[2])
import retarget_smpl_to_humanoid_surface_vector_batch as pipeline
from mujoco_geom_surface import geom_local_mesh
rng=np.random.default_rng(939);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);parts=['<mujoco><worldbody><body name="root" pos=".3 .1 .8" quat=".9 .1 .2 .3"><freejoint/>']
 for i,(kind,size) in enumerate([('sphere','.1'),('capsule','.1 .2'),('ellipsoid','.1 .2 .3'),('cylinder','.1 .2'),('box','.1 .2 .3')]):parts.append(f'<geom type="{kind}" size="{size}" pos="{i*.3} .2 .1" quat=".9 .2 .1 .3"/>')
 parts.append('</body></worldbody></mujoco>');(p/'model.xml').write_text(''.join(parts));m=mujoco.MjModel.from_xml_path(str(p/'model.xml'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
 for size in [1,2,64]:
  points=rng.normal(size=(size,3)).astype(np.float32)*.3;transform=np.array([[0,0,1],[1,0,0],[0,1,0]],np.float32);config=dict(robot=dict(name='test',xml=str(p/'model.xml'),sample_pose='raw',point_cloud_center='body:root',frame_transform=dict(smpl_to_robot_root_matrix=transform.tolist())))
  expected=pipeline.bind_robot_slots(m,SimpleNamespace(config_data=config),points);expected.pop('root_points');geoms=pipeline.visual_geom_ids(m,'auto');v,f,g,*_=pipeline.collect_root_mesh(m,d,geoms,'body:root');expected.update(root_vertices=v,root_faces=f,face_geoms=g)
  for geom in geoms:expected[f'vertices{geom}'],expected[f'faces{geom}']=geom_local_mesh(m,geom)
  np.savez(p/'in.npz',qpos=d.qpos.copy(),points=points,transform=transform);subprocess.run([sys.argv[1],str(p/'model.xml'),str(p/'in.npz'),str(p/'out.npz'),'body:root'],check=True)
  with np.load(p/'out.npz') as actual:
   for key,value in expected.items():assert value.shape==actual[key].shape and value.tobytes()==actual[key].tobytes(),(size,key,np.max(np.abs(value-actual[key])))
  count+=1
print(json.dumps(dict(exact=True,cases=count)))
