"""Offline slot dtype conversion fixtures against the original reader."""
import json,sys,subprocess
from pathlib import Path
import numpy as np
root,binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
from smpl_surface_retarget_common import load_slot_data
cases=[]
for dtype in ['<f4','>f4','<f8','>f8','<f2','>f2','i1','u1','<i2','>i2','<u2','<i4','>i4','<u4','<i8','>i8','<u8','?','<c8','>c8','<c16','S8','U8']:
 cases.append((dtype,np.array(['human','robot']),np.arange(18).reshape(2,3,3).astype(dtype)))
for dtype,values in [('object',['human','robot']),('i8',[1,2]),('?', [False,True]),('f8',[.25,1e20])]:
 cases.append(('names_'+dtype,np.array(values,dtype=dtype),np.arange(18,dtype=np.float32).reshape(2,3,3)))
reports=[]
for i,(label,names,points) in enumerate(cases):
 file=out/f'{i}.npz';result=out/f'{i}_out.npz';np.savez(file,names=names,points=points,center_modes=np.array(['body:pelvis','unknown']))
 expected=load_slot_data(file,'auto','points')
 p=subprocess.run([str(binary),str(file),'auto',str(result)],capture_output=True,text=True)
 assert p.returncode==0,(label,p.stderr)
 with np.load(result) as data:
  assert data['points'].tobytes()==expected[0].tobytes(),label
  assert data['name'].item()==expected[2] and data['center'].item()==expected[1],label
 reports.append({'fixture':label,'exact':True})
(out/'report.json').write_text(json.dumps(reports,indent=2)+'\n');print(len(reports),'slot dtype cases exact')
