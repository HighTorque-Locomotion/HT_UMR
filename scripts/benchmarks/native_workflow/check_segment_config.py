"""Module-specific default and override contract; offline Python oracle only."""
import importlib,json,subprocess,sys
from pathlib import Path
binary,repo,directory=sys.argv[1:];p=Path(directory);p.mkdir(parents=True,exist_ok=False);sys.path.insert(0,repo+'/scripts')
for module in ['retarget_body_segment_surface','retarget_body_segment_surface_hoi_hsi','retarget_body_segment_surface_adapt']:
 ref=importlib.import_module(module)
 for schema in ['17','19']:
  for override in [None,{'leftArm':{'sample_slots':3,'normal_cost':7.,'point_cost':.25}}]:
   body=dict(module=module,schema=schema)
   if override:body['cost_config']=override
   config=dict(solver=dict(body_segment=body));ref.configure_body_segment_surface(config=config)
   counts=ref.segment_sample_counts();points=ref.segment_cost_values('point_cost');normals=ref.segment_cost_values('normal_cost')
   expected={k:dict(sample_slots=counts[k],point_cost=points[k],normal_cost=normals[k]) for k in counts}
   path=p/'config.json';path.write_text(json.dumps(config));actual=json.loads(subprocess.check_output([binary,str(path)],text=True))
   assert list(expected)==list(actual),(module,schema,list(expected),list(actual))
   assert expected==actual,(module,schema,expected,actual)
   print(json.dumps(dict(module=module,schema=schema,override=bool(override),exact=True)),flush=True)
