"""NR wrapper stage, force, dry-run and failure behavior on an accepted fixture."""
import json,sys,subprocess,hashlib
from pathlib import Path
binary,repo,fixture,directory=map(Path,sys.argv[1:]);p=directory.resolve();p.mkdir(parents=True,exist_ok=False)
c=json.loads((fixture/'config.json').read_text());c['view']={'enabled':False};config=p/'config.json';config.write_text(json.dumps(c))
sys.path.insert(0,str(repo/'scripts'));import humanoid_retarget_pipeline_nr as ref
flags=['--config',str(config),'--defaults',str(repo/'humanoid_retarget_defaults_nr.json'),'--out',str(fixture/'result.npz'),'--skip-view']
saved=sys.argv;sys.argv=['nr']+flags
try:args=ref.parse_args()
finally:sys.argv=saved
base=ref.load_nr_config(args.config,args.defaults);root,key,seq=ref.resolve_nr_sequence(base,args.data,args.seq_key);runtime,_=ref.make_runtime_config(base,root,key,seq,p/'inspect',args);dataset=ref.dataset_out(runtime);slots=ref.slots_out(runtime)
def state():
 files=[dataset,fixture/'result.npz']+list(slots.parent.glob('*'))
 return {str(f):(f.stat().st_mtime_ns,hashlib.sha256(f.read_bytes()).hexdigest()) for f in files if f.is_file()}
cases=[['--stage',x] for x in ['prepare','build','train','retarget','all','view']]+[['--stage',x,'--dry-run','--force-build','--force-train','--force-retarget'] for x in ['prepare','build','train','retarget','all','view']]+[['--stage','build','--force-build'],['--stage','train','--force-train'],['--stage','retarget','--force-retarget'],['--stage','prepare','--seq-key','does_not_exist'],['--stage','prepare','--data',str(p/'absent')]]
for i,case in enumerate(cases):
 for label,cmd in [('reference',[sys.executable,str(repo/'scripts/humanoid_retarget_pipeline_nr.py')]),('native',[str(binary),'nr-pipeline','--root',str(repo)])]:
  before=state();log=p/f'{i}_{label}.log'
  with log.open('w') as f:run=subprocess.run(cmd+flags+case,stdout=f,stderr=subprocess.STDOUT)
  failure=i>=15
  assert (run.returncode!=0)==failure,(i,label,log.read_text()[-1500:])
  if '--dry-run' in case or case[1] in ['prepare','build','train'] and not any(x.startswith('--force') for x in case):assert before==state(),(i,label,'unexpected write')
  if failure:
   text=log.read_text();assert ('NR sequence' in text and 'First keys:' in text) if i==15 else 'Not an NR FBX/BVH root' in text
 print(json.dumps(dict(case=case,behavior_matches=True)),flush=True)
