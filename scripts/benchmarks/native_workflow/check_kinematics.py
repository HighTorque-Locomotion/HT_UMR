"""Offline differential oracle; never imported by the native runtime."""
import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
from retarget_smpl_to_humanoid_surface_vector import ground_penetration_constraint_slots
legacy = len(sys.argv) > 3 and sys.argv[3] == '--legacy'
ensure = '--ensure' in sys.argv
if legacy:
 from legacy_oracle import prepare
 prepare(Path(sys.argv[2]).parent)
 from umr_acceleration.kinematics import install
 install(common)
xml='''<mujoco><worldbody><geom name="floor" type="plane" size="3 3 .1"/><body pos="0.1 0.2 0.8"><freejoint/><geom type="sphere" size=".1"/><body pos=".1 .2 .3"><joint type="hinge" axis="1 2 3"/><geom type="box" size=".1 .2 .3" quat=".9 .1 .2 .3"/></body></body></worldbody></mujoco>'''
rng=np.random.default_rng(615);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);(p/'model.xml').write_text(xml)
 model=mujoco.MjModel.from_xml_path(str(p/'model.xml'));data=mujoco.MjData(model)
 for size in [1,2,3,16,128]:
  for repeat in range(4):
   template=dict(geom_ids=rng.integers(1,3,size,dtype=np.int32),local_pos=rng.normal(size=(size,3)).astype(np.float32),local_normals=rng.normal(size=(size,3)).astype(np.float32))
   qpos=model.qpos0.copy();qpos[:3]+=rng.normal(size=3);qpos[3:7]=rng.normal(size=4);qpos[3:7]/=np.linalg.norm(qpos[3:7]);qpos[-1]=rng.normal();common.set_qpos(model,data,qpos)
   ids=rng.integers(0,size,size*2,dtype=np.int32);cache=common.TemplateSlotKinematicsCache(model,data,template)
   expected={};expected['z_before']=cache.points_z(ids);expected['points']=cache.points(ids);expected['z_after']=cache.points_z(ids);expected['normals']=cache.normals(ids)
   if ensure:
    assert legacy
    cache.point_rotation_jacobians(ids[0])
    cache.ensure(ids)
   for i,slot in enumerate(ids):
    expected[f'jp{i}'],expected[f'jr{i}']=cache.point_rotation_jacobians(slot);expected[f'jn{i}']=cache.normal_jacobian(slot)
   limits={7:dict(joint_id=1,dof_id=6,lower=-.2,upper=.3)}
   expected['clamped']=common.clamp_joint_ranges(model,qpos,limits)
   for mode in range(4):
    expected[f'lower{mode}'],expected[f'upper{mode}']=common.qvel_step_bounds(model,qpos,.05,limits,bool(mode%2),np.array([6],dtype=np.int32),{6:dict(dof_id=6,max_dq=.09)} if mode>1 else {})
   ground_ids,ground_z=ground_penetration_constraint_slots(cache.points_z(ids),ids,3,-1.,0.)
   expected['ground_ids']=ground_ids.astype(np.float64);expected['ground_z']=ground_z
   collision=dict(geom_ids=np.arange(1,model.ngeom,dtype=np.int32),ground_geom_ids=np.array([0],np.int32),labels=['floor']+['robot']*(model.ngeom-1))
   for mode in range(2):
    j,d=common.compute_ground_penetration_collision_rows(model,data,collision,.01,.2,2) if mode else common.compute_robot_self_penetration_rows(model,data,collision,.3)
    expected[f'collision_d{mode}']=np.array(d,dtype=np.float64);expected[f'collision_j{mode}']=np.array(j,dtype=np.float64).reshape(-1,model.nv)
   expected['margins']=model.geom_margin.copy()
   np.savez(p/'in.npz'  ,geom=template['geom_ids'],pos=template['local_pos'],normal=template['local_normals'],qpos=qpos,ids=ids)
   subprocess.run([sys.argv[1],str(p/'model.xml'),str(p/'in.npz'),str(p/'out.npz')]+(['--legacy'] if legacy else [])+(['--ensure'] if ensure else []),check=True)
   with np.load(p/'out.npz') as result:
    for name,value in expected.items():
     assert value.shape==result[name].shape
     assert value.tobytes()==result[name].tobytes(),(size,repeat,name,np.max(np.abs(value-result[name])))
   count+=1
print(json.dumps(dict(exact=True,cases=count,backend="cpp" if legacy else "native")))
