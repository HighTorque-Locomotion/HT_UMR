"""Malformed mapping cases must fail safely, with matching reference category."""
import json,subprocess,sys
from pathlib import Path
import numpy as np
binary,root,mapping,report,slots,profile,work=sys.argv[1:];w=Path(work);w.mkdir(parents=True,exist_ok=False)
with np.load(mapping,allow_pickle=True) as f:base={k:f[k] for k in f.files}
import mujoco
model=mujoco.MjModel.from_xml_path(str(base['robot_xml']))
md=json.loads(Path(report).read_text());constrained={v['part_id'] for k,v in md['groups'].items() if k.endswith(('Arm','Hand','UpLeg','Leg','Foot'))};unconstrained=next(i for i,x in enumerate(base['source_part_ids']) if int(x) not in constrained)
cases=[]
def case(name,key,value):cases.append((name,key,value))
case('points_columns','robot_points',base['robot_points'][:,:2].copy())
case('short_geoms','robot_geom_ids',base['robot_geom_ids'][:4].copy())
case('short_parts','source_part_ids',base['source_part_ids'][:4].copy())
for name,value in [('positive_oob',model.ngeom),('negative_oob',-model.ngeom-1),('negative_valid',-1)]:
 a=base['robot_geom_ids'].copy();a[unconstrained]=value;case(name,'robot_geom_ids',a)
results=[]
for name,key,value in cases:
 data=dict(base);data[key]=value;file=w/(name+'.npz');np.savez(file,**data)
 common=['--mapping',str(file),'--mapping-report',report,'--slots',slots,'--profile',profile]
 runs=[]
 for kind,cmd in [('reference',[sys.executable,str(Path(root)/'scripts/local_regions/prepare.py')]),('native',[binary,'prepare-regions','--root',root])]:
  result=subprocess.run([*cmd,*common,'--out',str(w/(name+'_'+kind))],capture_output=True,text=True,timeout=120);(w/(name+'_'+kind+'.log')).write_text(result.stdout+result.stderr);assert result.returncode>0,(name,kind,result.returncode);runs.append(result)
 ref=runs[0].stderr.strip().splitlines()[-1].split(':')[0];assert ref in runs[1].stderr,(name,ref,runs[1].stderr);results.append(dict(case=name,category=ref))
(w/'parity.json').write_text(json.dumps(results,indent=2));print(json.dumps(dict(cases=len(results),safe=True,categories_match=True)))
