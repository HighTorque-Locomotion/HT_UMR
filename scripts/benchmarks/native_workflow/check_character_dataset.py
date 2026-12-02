"""Character correspondence: sampling, inverse matrix and float32 transforms."""
import json,sys,subprocess,copy
from pathlib import Path
import numpy as np
root,binary,base,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import humanoid_retarget_pipeline_character as ref
from humanoid_retarget_config import load_config,robot_config,resolve_path
c=load_config(base);robot=robot_config(c);robot['xml']=str(resolve_path(robot['xml'],c));robot['to_smpl_frame']=False
base={'extends':[],'robot':robot,'source_character':{'xml':str(root/'assets/mimickit/humanoid.xml')},'correspondence':{'dataset':{'num_points':257,'seed':31,'surface_oversample_ratio':3,'exterior_surface':False}}}
reports=[]
for i,(convert,matrix) in enumerate([(False,np.eye(3)),(True,[[0,1,0],[0,0,1],[1,0,0]]),(False,[[.91,.23,-.17],[.05,1.2,.43],[.31,-.27,.83]]),(False,np.eye(3)*(1+2e-6)),(False,np.zeros((3,3)))]):
 case=out/str(i);case.mkdir();config=copy.deepcopy(base)
 config['source_character']['to_smpl_frame']=convert;config['robot']['to_smpl_frame']=convert
 config['robot']['frame_transform']={'smpl_to_robot_root_matrix':np.asarray(matrix).tolist()}
 config['correspondence']['dataset']['out']=str(case/'dataset.npz')
 file=case/'config.json';file.write_text(json.dumps(config));c=ref.absolutize_paths(ref.load_character_config(file))
 try:
  ref.build_character_correspondence_dataset(c,force=True)
  with np.load(case/'dataset.npz',allow_pickle=True) as data:expected={k:data[k] for k in data.files}
  error=None
 except Exception as e:error=type(e).__name__
 proc=subprocess.run([str(binary),'character-pipeline','--root',str(root),'--config',str(file),'--stage','build','--force-build'],capture_output=True,text=True)
 (case/'native.log').write_text(proc.stdout+proc.stderr)
 if error:
  assert proc.returncode!=0,(i,error)
 else:
  assert proc.returncode==0,(i,proc.stderr)
  with np.load(case/'dataset.npz',allow_pickle=True) as data:
   assert data.files==list(expected),(i,'fields')
   for k,x in expected.items():
    y=data[k];assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(i,k,float(np.max(np.abs(x-y))) if x.dtype.kind not in 'UOS' else (x,y))
 reports.append({'fixture':i,'convert':convert,'matrix':np.asarray(matrix).tolist(),'reference_error':error,'exact' if not error else 'both_rejected':True})
(out/'report.json').write_text(json.dumps(reports,indent=2)+'\n');print(json.dumps(reports),flush=True)
