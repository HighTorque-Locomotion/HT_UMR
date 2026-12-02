"""Differential complete-iteration fixture; Python is an offline oracle only."""
import sys,tempfile,subprocess,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
import retarget_smpl_to_humanoid_surface_vector as retarget
backend=next((v.split('=',1)[1] for v in sys.argv if v.startswith('--backend=')), 'native')
if backend!='native':
 from legacy_oracle import prepare
 prepare(Path(sys.argv[2]).parent)
 from umr_acceleration import enable
 enable(retarget,backend)
xml='''<mujoco><worldbody><geom name="floor" type="plane" size="3 3 .1"/><body pos="0.1 0.2 0.8"><freejoint/><geom type="sphere" size=".1"/><body pos=".1 .2 .3"><joint type="hinge" axis="1 2 3"/><geom type="box" size=".1 .2 .3" quat=".9 .1 .2 .3"/></body></body></worldbody></mujoco>'''
args=SimpleNamespace(iters=3,damping=.01,smooth_cost=.2,temporal_smooth_cost=.1,ground_contact_map_threshold=.1,ground_contact_map_max_points=3,self_contact_map_cost=.3,object_contact_map_threshold=.1,object_contact_map_max_points=5,ground_contact_anchor_cost=.4,ground_contact_map_cost=2.,object_contact_map_cost=.3,robot_self_penetration_cost=0.,robot_self_penetration_hard_constraint=False,robot_object_penetration_soft_cost=0.,robot_object_hard_constraint=False,step_limit_mode='box_l2',root_step_limit_mode='box_l2',max_dq=.2,global_step_size=.2,root_max_translation_dq=.15,root_max_rotation_dq=.1,root_global_translation_step_size=.15,root_global_rotation_step_size=.1,ground_penetration_hard_constraint_mode='surface_slots_all',ground_penetration_hard_constraint=False,ground_penetration_max_points=3,ground_penetration_threshold=.2,ground_penetration_margin=.001,ground_penetration_hard_slack=True,ground_penetration_hard_slack_cost=20.)
trajectory_test='--trajectory' in sys.argv
if trajectory_test:
 import ast
 tree=ast.parse(Path(pipeline_path:=retarget.__file__.replace('retarget_smpl_to_humanoid_surface_vector.py','retarget_smpl_to_humanoid_surface_vector_batch.py')).read_text())
 function=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='select_bidirectional_dp')
 namespace=dict(np=np,args=SimpleNamespace(trajectory_warm_start_bidirectional_continuity_cost=.01,trajectory_warm_start_bidirectional_switch_cost=.01),joint_qpos_addrs=np.array([7]))
 exec(compile(ast.Module(body=[function],type_ignores=[]),pipeline_path,'exec'),namespace)
 select_dp=namespace['select_bidirectional_dp']
rng=np.random.default_rng(719);count=0
original_qp=common.solve_clarabel_qp_step;original_clamp=common.clamp_joint_ranges
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);(p/'model.xml').write_text(xml);model=mujoco.MjModel.from_xml_path(str(p/'model.xml'));data=mujoco.MjData(model)
 for mode in (range(0,64,7) if trajectory_test else range(64)):
  size=16;template=dict(geom_ids=rng.integers(1,3,size,dtype=np.int32),local_pos=(rng.normal(size=(size,3))*.1).astype(np.float32),local_normals=rng.normal(size=(size,3)).astype(np.float32));qpos=model.qpos0.copy();qpos[2]=.15;qpos[-1]=rng.normal()*.1;common.set_qpos(model,data,qpos);ids=np.arange(size,dtype=np.int32);source=common.template_points_to_world(data,template,ids)+rng.normal(size=(size,3))*.02;prev=qpos+rng.normal(size=len(qpos))*.01;prev2=prev+rng.normal(size=len(qpos))*.01;costs=rng.uniform(.1,2,size);targets=rng.normal(size=(size,3));normal_costs=rng.uniform(.01,.1,size);ground=np.zeros(size);ground_weight=rng.uniform(0,.1,size);pairs=np.array([[0,1],[3,4],[2,8],[5,9]],np.int32);pair_dist=np.full(4,.7);pair_weight=rng.uniform(.1,1,4)
  object_dist=rng.uniform(0,.2,size);object_ids=rng.integers(-1,size+1,size,dtype=np.int32);object_vectors=rng.normal(size=(size,3))*.1
  if '--edge' in sys.argv:
   assert backend!='native','NaN costs exercise legacy positive-mask semantics'
   ids=rng.permutation(np.concatenate([ids,ids[::3]])).astype(np.int32)
   costs[0]=np.nan;costs[2]=-1.;normal_costs[1]=np.nan;normal_costs[3]=0.
  np.savez(p/'in.npz' ,geom=template['geom_ids'],pos=template['local_pos'],normal=template['local_normals'],qpos=qpos,prev=prev,prev2=prev2,source=source,ids=ids,costs=costs,targets=targets,normal_costs=normal_costs,ground=ground,ground_weight=ground_weight,pairs=pairs,pair_dist=pair_dist,pair_weight=pair_weight,object_dist=object_dist,object_ids=object_ids,object_vectors=object_vectors)
  expected={};iteration=[0]
  def capture(J,r,*a,**kw):
   i=iteration[0];expected[f'J{i}']=J.copy();expected[f'r{i}']=r.copy();dq=original_qp(J,r,*a,**kw);expected[f'dq{i}']=dq.copy();return dq
  def clamp(*a,**kw):
   result=original_clamp(*a,**kw);expected[f'qpos{iteration[0]}']=result.copy();iteration[0]+=1;return result
  common.solve_clarabel_qp_step=capture;common.clamp_joint_ranges=clamp;args.ground_penetration_hard_constraint=bool(mode&8)
  q,cost=retarget.solve_frame_body_segment_qp(model,data,qpos,prev,prev2,source,targets if mode&1 else None,None,ids,None,costs,normal_costs if mode&1 else None,dict(slot_pairs=pairs,distances=pair_dist,weights=pair_weight) if mode&4 else None,ground if mode&2 else None,ground_weight if mode&2 else None,dict(distances=object_dist,object_ids=object_ids,pair_vectors=object_vectors,object_points=source,mode="robot_slot_object" if mode&32 else "world_points") if mode&16 else None,template,np.array([7]),np.array([6]),args,joint_limits_by_qpos={7:dict(joint_id=1,dof_id=6,lower=-1.,upper=1.)})
  expected['qpos']=q;expected['cost']=np.array([cost]);common.solve_clarabel_qp_step=original_qp;common.clamp_joint_ranges=original_clamp
  if trajectory_test:
   directions=[]
   for reverse in [False,True]:
    qs=np.empty((12,model.nq),np.float32);cs=np.empty(12,np.float32);last=last2=None;anchors={}
    for frame in (range(11,-1,-1) if reverse else range(12)):
     shifted=source.copy();shifted[:,0]+=float(frame)*.001
     qi=qpos.copy() if last is None else last.copy()
     qo,co=retarget.solve_frame_body_segment_qp(model,data,qi,last,last2,shifted,targets if mode&1 else None,None,ids,None,costs,normal_costs if mode&1 else None,dict(slot_pairs=pairs,distances=pair_dist,weights=pair_weight) if mode&4 else None,ground if mode&2 else None,ground_weight if mode&2 else None,dict(distances=object_dist,object_ids=object_ids,pair_vectors=object_vectors,object_points=source,mode="robot_slot_object" if mode&32 else "world_points") if mode&16 else None,template,np.array([7]),np.array([6]),args,iters=5 if last is None else 3,joint_limits_by_qpos={7:dict(joint_id=1,dof_id=6,lower=-1.,upper=1.)},ground_contact_anchor_state=anchors)
     qs[frame]=qo;cs[frame]=co;last2=last;last=qo
    directions.append((qs,cs))
   mask,dp=select_dp(*directions[0],*directions[1]);selected_q=directions[0][0].copy();selected_c=directions[0][1].copy();selected_q[mask]=directions[1][0][mask];selected_c[mask]=directions[1][1][mask]
   for prefix,(qq,cc) in zip(['forward','backward','selected'],directions+[(selected_q,selected_c)]):expected[prefix+'_qpos']=qq.astype(np.float64);expected[prefix+'_costs']=cc.astype(np.float64)
   expected['dp']=dp;expected['mask']=mask.astype(np.float64)
  subprocess.run([sys.argv[1],str(p/'model.xml'),str(p/'in.npz'),str(p/'out.npz'),str(mode)]+(['trajectory'] if trajectory_test else [])+([backend] if backend!='native' else []),check=True)
  with np.load(p/'out.npz') as actual:
   for key,value in expected.items():
    assert value.shape==actual[key].shape,(mode,key,value.shape,actual[key].shape)
    assert value.tobytes()==actual[key].tobytes(),(mode,key,np.max(np.abs(value-actual[key])))
  count+=1
print(json.dumps(dict(exact=True,cases=count,iterations=3,backend=backend,edge="--edge" in sys.argv)))
