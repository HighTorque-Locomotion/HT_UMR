"""Offline exact comparison of original visualizer prop CSV transforms."""
import json,sys,subprocess,csv
from pathlib import Path
import numpy as np
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
rng=np.random.default_rng(579);values=np.concatenate([rng.normal(size=(29,3)),rng.normal(size=(29,4))],axis=1)
path=directory/'motion.csv'
with path.open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['px','py','pz','qx','qy','qz','qw']);w.writerows(values)
ids=np.array([0,2,2,-1,28,200,5,7],np.int32);np.save(directory/'ids.npy',ids)
cases=[]
for up in ['y','Y','z']:
 for convert in [False,True]:
  for align in [False,True]:
   cases.append(dict(output_up=up,convert_y_up=convert,ground_align=align,floor_y=.413,ground_offset=-.107,scale=.73,offset=[.123,-.352,.809]))
cases.extend([dict(cases[0],scale=1e50),dict(cases[-1],scale=1.,floor_y=0.,ground_offset=0.,offset=[0.,0.,0.])])
reports=[]
for i,o in enumerate(cases):
 options=directory/f'{i}.json';options.write_text(json.dumps(o));actual=directory/f'{i}.npz'
 expected=ref.load_noitom_prop_motion(path,ids,{},o['output_up'],o['convert_y_up'],o['ground_align'],o['floor_y'],o['ground_offset'],o['scale'],o['offset'])
 subprocess.run([str(binary),str(path),str(options),str(directory/'ids.npy'),str(actual)],check=True)
 with np.load(actual) as data:
  for key in ['positions','quats_wxyz','num_rows']:
   a=np.asarray(expected[key]);b=data[key]
   assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(i,key,a.dtype,b.dtype,np.max(np.abs(a-b)))
 reports.append(dict(case=i,fields_exact=True))
for name,contents in [('empty',''),('header','px,py,pz,qx,qy,qz,qw\n'),('missing','px,py\n1,2\n')]:
 p=directory/f'{name}.csv';p.write_text(contents);o=cases[0]
 assert ref.load_noitom_prop_motion(p,ids,{},o['output_up'],o['convert_y_up'],o['ground_align'],o['floor_y'],o['ground_offset'],o['scale'],o['offset']) is None
 out=directory/f'{name}.npz';subprocess.run([str(binary),str(p),str(directory/'0.json'),str(directory/'ids.npy'),str(out)],check=True)
 with np.load(out) as z:assert not z.files
 reports.append(dict(case=name,missing_motion=True))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
