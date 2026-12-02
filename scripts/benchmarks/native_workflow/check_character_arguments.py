"""Offline character CLI/config parity; every declared flag exercised."""
import contextlib,io,json,sys,subprocess
from pathlib import Path
root,binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import retarget_character_to_humanoid_surface_vector as ref
base=out/'base.json';base.write_text(json.dumps({'source_character':{'xml':str(root/'assets/mimickit/humanoid.xml'),'name':'mimickit_humanoid_character'},'robot':{'name':'unitree_g1','xml':str(root/'assets/mimickit/humanoid.xml'),'point_cloud_center':'body:pelvis'}}))
schema_path=Path(__file__).resolve().parents[3]/'native/include/umr/character_argument_schema.inc'
if not schema_path.exists():schema_path=binary.parent.parent/'native/include/umr/character_argument_schema.inc'
schema=json.loads(schema_path.read_text().split('R"UMR_SCHEMA(')[1].split(')UMR_SCHEMA"')[0])
cases=[[]]
for spec in schema['flags']:
 flag=spec['flags'][0]
 if flag=='--config':continue
 if spec['action']=='store_true' or spec['action']=='store_false':cases.append([flag]);continue
 value=(spec['choices'] or [3 if spec['type']=='int' else .37 if spec['type']=='float' else '/tmp/character-test' if spec['type']=='Path' else 'fixture'])[0]
 cases.append([flag,str(value)])
reports=[]
for i,args in enumerate(cases):
 cli=['--config',str(base),*args];sys.argv=['reference',*cli]
 with contextlib.redirect_stdout(io.StringIO()):expected=vars(ref.parse_args())
 expected=json.loads(json.dumps(expected,default=str))
 proc=subprocess.run([str(binary),str(root),*cli],capture_output=True,text=True)
 assert proc.returncode==0,(args,proc.stderr)
 actual=json.loads(proc.stdout)
 assert expected==actual,(args,{k:(expected.get(k),actual.get(k)) for k in expected.keys()|actual.keys() if expected.get(k)!=actual.get(k)})
 reports.append({'argv':args,'exact':True})
(out/'report.json').write_text(json.dumps(reports,indent=2)+'\n');print(len(reports),'cases exact')
