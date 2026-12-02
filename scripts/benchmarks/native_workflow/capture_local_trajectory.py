"""Offline unchanged production local-region trajectory and failure oracle."""
import inspect,json,runpy,sys,shutil
from pathlib import Path
import numpy as np
scripts,config,prepared,output=sys.argv[1:5]
root=Path(output);root.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,scripts)
import retarget_smpl_to_humanoid_surface_vector as rt
original=rt.solve_frame_body_segment_qp
qs=[];costs=[];frames=[];reverse=[];current=0;backward=False;status='';result_path=None
def capture(*args,**kwargs):
    global current,backward,result_path
    local=inspect.currentframe().f_back.f_locals
    result_path=Path(local['args'].out)
    current=int(local['out_idx']);backward='backward' in local['desc']
    q,c=original(*args,**kwargs)
    qs.append(q.copy());costs.append(c);frames.append(current);reverse.append(backward)
    return q,c
rt.solve_frame_body_segment_qp=capture
sys.argv=['retarget','--config',config,'--prepared',prepared,'--audit-dir',str(root/'audit'),'--backend','native']
try:runpy.run_path(str(Path(scripts)/'local_regions/retarget.py'),run_name='__main__')
except Exception as error:
    status=str(error)
    print(type(error).__name__,status,flush=True)
finally:
    if not status and result_path is not None:shutil.copy2(result_path,root/'result.npz')
    np.savez(root/'trajectory.npz',qpos=np.array(qs),cost=np.array(costs),out_idx=np.array(frames,np.int32),reverse=np.array(reverse,bool))
    report=dict(error=status,completed=len(qs),frame=current,reverse=backward)
    (root/'trajectory.npz.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
