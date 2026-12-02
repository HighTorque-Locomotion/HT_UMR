import sys,tempfile,subprocess,json,contextlib,io
from pathlib import Path
sys.path.insert(0,sys.argv[2])
import retarget_smpl_to_humanoid_surface_vector_batch as batch
count=0
root=Path(sys.argv[2]).resolve().parent
configs=list(root.glob('robot_configs/*.json'))
if not configs:configs=list(root.glob('configs/*.json'))
configs=[p for p in configs if 'schema' not in p.name]
for config in configs:
 for overrides in [[],['--start','3','--end','29','--stride','2','--no-project-robot-slots','--surface-normal-mode','direct','--smplx-batch-size','17']]:
  argv=['--config',str(config),*overrides]
  try:
   with contextlib.redirect_stdout(io.StringIO()):expected=vars(batch.parse_args(argv))
  except Exception as error:
   print('oracle rejected',config.name,type(error).__name__,str(error)[:120]);continue
  expected=json.loads(json.dumps(expected,default=str))
  process=subprocess.run([sys.argv[1],'inspect-args','--root',str(root),*argv],text=True,capture_output=True,check=True)
  actual=json.loads(process.stdout)
  assert expected==actual,(config,[(k,expected.get(k),actual.get(k)) for k in expected.keys()|actual.keys() if expected.get(k)!=actual.get(k)])
  count+=1
assert count
print(json.dumps(dict(exact=True,cases=count)))
