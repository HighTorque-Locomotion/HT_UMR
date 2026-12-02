"""AdaPT stage selection, reuse, force and dry-run paired oracle."""
import sys,subprocess,json,hashlib,shutil
from pathlib import Path
import numpy as np,torch
binary,repo,fixture,directory=sys.argv[1:];fixture=Path(fixture);p=Path(directory);p.mkdir(parents=True,exist_ok=False)
c=json.loads((fixture/'config.json').read_text());output=fixture/'output';base=fixture/'reference'
s=Path(__file__).with_name('check_adapt_pipeline.py').read_text();exec(s[s.index('def equal('):s.index('files=[]')])
def compare():
 for f in base.rglob('*'):
  if not f.is_file():continue
  rel=f.relative_to(base);other=output/rel;assert other.exists(),rel
  if f.suffix=='.npz':
   with np.load(f,allow_pickle=True) as a,np.load(other,allow_pickle=True) as b:
    assert a.files==b.files
    for k in a.files:equal(a[k],b[k],str(rel)+'.'+k)
  elif f.suffix=='.pt':equal(torch.load(f,weights_only=False,map_location='cpu'),torch.load(other,weights_only=False,map_location='cpu'),str(rel))
  elif f.suffix=='.json':assert json.loads(f.read_text())==json.loads(other.read_text()),rel
  else:assert f.read_bytes()==other.read_bytes(),rel
cases=[['--stage',stage,'--dry-run','--force-prepare','--force-build','--force-train','--force-retarget'] for stage in ['all','prepare','build','train','retarget','correspondence-viewer','view']]
cases += [['--stage','all','--skip-view'],['--stage','prepare','--force-prepare'],['--stage','build','--force-build'],['--stage','train','--force-train'],['--stage','retarget','--force-retarget'],['--stage','correspondence-viewer'],['--stage','view']]
for i,flags in enumerate(cases):
 for name,cmd in [('reference',[sys.executable,str(Path(repo)/'scripts/humanoid_retarget_pipeline_adapt.py')]),('native',[binary,'adapt-pipeline','--root',repo])]:
  before={str(f):f.stat().st_mtime_ns for f in output.rglob('*') if f.is_file()}
  with (p/(str(i)+'_'+name+'.log')).open('w') as log:subprocess.run(cmd+['--config',str(fixture/'config.json')]+flags,stdout=log,stderr=subprocess.STDOUT,check=True)
  if '--dry-run' in flags:assert before=={str(f):f.stat().st_mtime_ns for f in output.rglob('*') if f.is_file()}
  compare()
 print(json.dumps(dict(case=i,args=flags,exact=True)),flush=True)
