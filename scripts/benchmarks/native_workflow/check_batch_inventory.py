"""Native inventory reuse and correspondence-only summary parity."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
binary,scripts,fixture=sys.argv[1:];fixture=Path(fixture);sys.path.insert(0,scripts)
import humanoid_retarget_pipeline_batch as p
from humanoid_retarget_pipeline import smpl_template_config
with tempfile.TemporaryDirectory() as temp:
 w=Path(temp);base=p.load_config(fixture/'config.json');motions=sorted((fixture/'inputs').glob('*.npz'));templates={};items=[]
 for motion in motions:
  name=smpl_template_config(p.template_config_for_motion(base,motion,{}))['name'];templates.setdefault(name,dict(example_motion=str(motion)));items.append(dict(motion=str(motion),template=name))
 inventory=w/'inventory.json';inventory.write_text(json.dumps(dict(templates=templates,motion_templates=items[::-1])))
 batch=json.loads((fixture/'batch.json').read_text());batch['batch'].update(output_root=str(w/'out'),temp_config_root=str(w/'configs'));batchfile=w/'batch.json';batchfile.write_text(json.dumps(batch))
 for flag in ['--inventory-summary','--motion-inventory']:
  argv=['--config',str(fixture/'config.json'),'--batch-config',str(batchfile),flag,str(inventory),'--correspondence-only','--dry-run']
  env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
  subprocess.run([sys.executable,str(Path(scripts)/'humanoid_retarget_pipeline_batch.py'),*argv],env=env,check=True,stdout=subprocess.DEVNULL)
  report=w/'out'/base['robot']['name']/'correspondence_summary.json';expected=json.loads(report.read_text())
  subprocess.run([binary,'batch','--root',str(p.ROOT),*argv],env=env,check=True,stdout=subprocess.DEVNULL)
  assert json.loads(report.read_text())==expected,flag
 print(json.dumps(dict(exact=True,cases=2,inventory_modes=True,correspondence_only=True)))
