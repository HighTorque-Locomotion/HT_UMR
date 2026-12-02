"""Offline original trajectory oracle; retains both directional frame outputs."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[1])
import retarget_smpl_to_humanoid_surface_vector_batch as pipeline
root=Path(sys.argv[2]);root.mkdir(exist_ok=True,parents=True)
original=pipeline.solve_frame_body_segment_qp;qs=[];costs=[]
def capture(*a,**kw):
 q,c=original(*a,**kw);qs.append(q.copy());costs.append(c);return q,c
pipeline.solve_frame_body_segment_qp=capture
pipeline.main(sys.argv[3:]);np.savez(root/'directional.npz',qpos=np.array(qs),cost=np.array(costs));print(json.dumps(dict(frame_calls=len(qs))))
