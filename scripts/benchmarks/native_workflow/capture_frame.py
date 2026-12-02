"""Capture unchanged real frame calls for standalone native differential tests."""
import inspect,json,sys
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0,sys.argv[1])
import retarget_smpl_to_humanoid_surface_vector_batch as pipeline
root=Path(sys.argv[2]);root.mkdir(parents=True,exist_ok=True)
original=pipeline.solve_frame_body_segment_qp;signature=inspect.signature(original);count=0
class Captured(Exception):pass
def plain(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,Path):return str(v)
 if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [plain(x) for x in v]
 return v
def capture(*args,**kwargs):
 global count
 bound=signature.bind(*args,**kwargs);bound.apply_defaults();v=bound.arguments
 directory=root/str(count);directory.mkdir(exist_ok=True)
 arrays={};mapping={'qpos':'qpos_init','prev':'qpos_prev','prev2':'qpos_prev2','source':'source_slots','targets':'source_slot_normals','normal_targets':'source_surface_normal_targets','ids':'selected_slot_ids','costs':'surface_point_slot_costs','normal_costs':'surface_normal_slot_costs','ground':'source_ground_contact_distances','ground_weight':'source_ground_contact_weight_distances','joint_qpos':'joint_qpos_addrs','joint_dofs':'joint_dof_addrs'}
 for out,key in mapping.items():
  if v[key] is not None:arrays[out]=np.asarray(v[key],dtype=np.int32 if out in ['ids','joint_qpos','joint_dofs'] else np.float64)
 template=v['robot_template'];arrays.update(geom=np.asarray(template['geom_ids'],np.int32),pos=np.asarray(template['local_pos'],np.float32),normal=np.asarray(template['local_normals'],np.float32))
 contact=v['source_self_contact_map']
 if contact is not None:arrays.update(pairs=np.asarray(contact['slot_pairs'],np.int32),pair_dist=np.asarray(contact['distances'],np.float64),pair_weight=np.asarray(contact.get('weights',np.ones(len(contact['distances']),np.float32)),np.float64))
 anchors=v['ground_contact_anchor_state'] or {};arrays['anchor_ids']=np.array(list(anchors),np.int32);arrays['anchor_points']=np.array(list(anchors.values()),np.float64).reshape(-1,3)
 if v['object_contact_frame'] is not None:raise RuntimeError('fixture serializer object branch pending')
 settings=plain(vars(v['args']))
 caller=inspect.currentframe().f_back.f_locals
 if 'robot_tpose_normals_smpl' in caller:arrays['reference_normals']=np.asarray(caller['robot_tpose_normals_smpl'],np.float32)
 initial=caller.get('initial_qpos_for_frame')
 if initial is not None:
  closure=dict(zip(initial.__code__.co_freevars,[cell.cell_contents for cell in initial.__closure__]))
  arrays['q_body_zero']=np.asarray(closure['q_body_zero'],np.float64)
 config=dict(args=settings,frame_iters=v['iters'],limits=[dict(plain(info),qpos_id=int(adr)) for adr,info in (v['joint_limits_by_qpos'] or {}).items()],dof_boxes=list(plain(getattr(v['args'],'dof_max_dq_box_by_dof',{}) or {}).values()),self_cache=plain(v['robot_self_penetration_cache']),ground_cache=plain(v['ground_penetration_collision_cache']))
 (directory/'config.json').write_text(json.dumps(config));np.savez(directory/'input.npz',**arrays);mujoco.mj_saveLastXML(str(directory/'model.xml'),v['model'])
 expected={};iteration=[0];common=pipeline.common;qp=common.solve_clarabel_qp_step;clamp=common.clamp_joint_ranges
 def capture_qp(J,r,*a,**kw):
  i=iteration[0];expected[f'J{i}']=J.copy();expected[f'r{i}']=r.copy();dq=qp(J,r,*a,**kw);expected[f'dq{i}']=dq.copy();return dq
 def capture_clamp(*a,**kw):
  result=clamp(*a,**kw);expected[f'qpos{iteration[0]}']=result.copy();iteration[0]+=1;return result
 common.solve_clarabel_qp_step=capture_qp;common.clamp_joint_ranges=capture_clamp
 try:q,cost=original(*args,**kwargs)
 finally:common.solve_clarabel_qp_step=qp;common.clamp_joint_ranges=clamp
 expected.update(qpos=q,cost=np.array([cost]));np.savez(directory/'expected.npz',**expected);count+=1
 if count>=3:raise Captured()
 return q,cost
pipeline.solve_frame_body_segment_qp=capture
try:pipeline.main(sys.argv[3:])
except Captured:pass
print(json.dumps(dict(captured=count)))
