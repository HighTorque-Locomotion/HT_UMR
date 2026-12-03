"""Inspect positional consequence of completed repeatability runs; no simulation."""
import argparse,itertools,json
from pathlib import Path
import mujoco
import numpy as np
p=argparse.ArgumentParser();p.add_argument('work',type=Path);a=p.parse_args()
groups={k:[] for k in ('reference','native')}
for kind in groups:
 for file in sorted(a.work.glob('workflow_'+kind+'_*.npz')):
  with np.load(file,allow_pickle=True) as z:
   model=mujoco.MjModel.from_xml_path(str(z['robot_xml'].item()));data=mujoco.MjData(model);positions=[]
   for qpos in z['qpos']:
    data.qpos[:]=qpos;mujoco.mj_forward(model,data);positions.append(data.xpos.copy())
   groups[kind].append(np.asarray(positions))
 assert len(groups[kind])>=2
report={}
for label,x,y in [('reference',groups['reference'],None),('native',groups['native'],None),('cross',groups['reference'],groups['native'])]:
 pairs=itertools.combinations(x,2) if y is None else itertools.product(x,y)
 report[label]={'all_robot_body_origins_max_displacement_m':max(float(np.linalg.norm(a-b,axis=-1).max()) for a,b in pairs)}
(a.work/'robot_geometry.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
