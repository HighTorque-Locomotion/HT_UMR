"""Offline differential oracle for the existing PiPlus prepared binding adapter."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import mujoco

p = argparse.ArgumentParser()
p.add_argument('scripts')
p.add_argument('binary')
p.add_argument('config')
p.add_argument('prepared')
p.add_argument('output')
a = p.parse_args()
sys.path.insert(0, a.scripts)
import retarget_smpl_to_humanoid_surface_vector as rt
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
sys.argv = ['oracle', '--config', a.config, '--slots', str(Path(a.prepared)/'constrained_slots.npz')]
args = rt.parse_args()
print('ARGS_READY', flush=True)
# The same XML preparation used by main, with its output next to this fixture.
# A supplied existing floating XML is sufficient for the binding contract.
model = mujoco.MjModel.from_xml_path(str(args.robot_xml))
config = args.config_data
(out/'config.json').write_text(json.dumps(config))
prepared = np.load(Path(a.prepared)/'regions.npz')
slots = np.load(Path(a.prepared)/'constrained_slots.npz')
names = slots['names'].astype(str).tolist()
robot_index = names.index(args.robot_name)
points = slots['reconstructed_slots'][robot_index].astype(np.float32)
# Call the upstream binder, then reproduce only the production adapter body.
import inspect
print(inspect.signature(rt.bind_robot_slots), flush=True)
print('ROBOT_XML', args.robot_xml, flush=True)
np.savez(out/'input.npz', points=points)
(out/'metadata.json').write_text(json.dumps({'xml':str(args.robot_xml),'robot':args.robot_name}))
binding = rt.bind_robot_slots(model, args, points, source_model_type='smplx')
d = mujoco.MjData(model)
pose = rt.robot_sample_qpos_for_pose(config, rt.robot_sample_pose_for_source(config,'smplx'))
rt.apply_joint_qpos(model,d,pose,required=False)
mujoco.mj_forward(model,d)
root_points = binding['root_points'].copy()
for i in np.flatnonzero(prepared['constrained']):
    body = model.body(str(prepared['body_names'][i])).id
    geom = np.flatnonzero(model.geom_bodyid == body)[prepared['geom_ordinal'][i]]
    binding['geom_ids'][i] = geom
    binding['local_pos'][i] = prepared['local_pos'][i]
    binding['local_normals'][i] = prepared['local_normals'][i]
    root_points[i] = prepared['robot_points'][i] - d.xpos[model.body('torso_link').id]
world = np.array([d.geom_xmat[g].reshape(3,3) @ pos + d.geom_xpos[g] for g,pos in zip(binding['geom_ids'],binding['local_pos'])])
error = np.linalg.norm(world[prepared['constrained']]-prepared['robot_points'][prepared['constrained']],axis=1)
assert error.max()<1e-6
expected = dict(root_points=root_points,geom=binding['geom_ids'],pos=binding['local_pos'],normal=binding['local_normals'],world=world,qpos=d.qpos,error=np.array(error.max()))
np.savez(out/'expected.npz',**expected)
subprocess.run([a.binary,str(args.robot_xml),str(out/'config.json'),str(Path(a.prepared)/'constrained_slots.npz'),args.robot_name,str(Path(a.prepared)/'regions.npz'),str(out/'actual.npz')],check=True)
actual=np.load(out/'actual.npz')
report={}
for key,value in expected.items():
    got=actual[key]
    report[key]=dict(exact=got.dtype==value.dtype and got.shape==value.shape and got.tobytes()==value.tobytes(),max_abs=float(np.max(np.abs(got.astype(float)-value.astype(float)))))
(out/'parity.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
assert all(x['exact'] for x in report.values())
