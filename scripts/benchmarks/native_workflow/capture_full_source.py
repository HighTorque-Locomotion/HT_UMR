"""Capture the unchanged non-batch entry with its production region wrapper."""
import inspect,json,runpy,sys
from pathlib import Path
import numpy as np
scripts,config,prepared,output=sys.argv[1:5]
root=Path(output);root.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,scripts)
import retarget_smpl_to_humanoid_surface_vector as rt
class Captured(Exception): pass
def capture(*args,**kwargs):
    frame=inspect.currentframe().f_back
    while frame and 'vertices_scaled' not in frame.f_locals:
        frame=frame.f_back
    assert frame is not None
    v=frame.f_locals
    names={'source_slots':'source_slots','source_slot_normals':'source_slot_normals','joints_scaled':'joints_scaled','normal_targets':'surface_normal_targets','source_slot_part_ids':'source_slot_part_ids','selected_slot_ids':'selected_slot_ids','ground':'source_ground_contact_distances','raw_ground':'raw_source_ground_contact_distances','ground_weights':'source_ground_contact_weight_distances','self_contact_pair_ids':'packed_self_contact_pair_ids','self_contact_distances':'packed_self_contact_distances','self_contact_counts':'source_self_contact_counts','self_contact_weights':'packed_self_contact_weights'}
    print('LOCAL_KEYS',sorted(v),flush=True)
    arrays={key:np.asarray(v[name]) for key,name in names.items() if v.get(name) is not None}
    arrays.update(ground_z=np.array([v['ground_z']],np.float32),smpl_scale=np.array([v['smpl_scale']],np.float32),frame_ids=v['frame_ids'],reference_normals=v['robot_tpose_normals_smpl'])
    np.savez(root/'features.npz',**arrays)
    (root/'args.json').write_text(json.dumps(vars(v['args']),default=str,indent=2))
    raise Captured()
rt.solve_frame_body_segment_qp=capture
sys.argv=['retarget','--config',config,'--prepared',prepared,'--audit-dir',str(root/'audit'),'--backend','native']
try: runpy.run_path(str(Path(scripts)/'local_regions/retarget.py'),run_name='__main__')
except Captured: print('CAPTURED_FULL_SOURCE',flush=True)
