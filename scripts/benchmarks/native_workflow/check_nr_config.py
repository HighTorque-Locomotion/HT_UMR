"""Dedicated NR wrapper config and override semantics, offline oracle."""
import json,sys,subprocess,argparse
from pathlib import Path
binary,repo,base,directory=map(Path,sys.argv[1:]);p=directory.resolve();p.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import humanoid_retarget_pipeline_nr as ref
for i,extra in enumerate([[],['--seq-key','MWVOPT_20260703000055_1_1783069098_motion_actor_retarget.bvh'],['--start','-2','--end','10','--stride','3','--max-frames','2','--out',str(p/'custom.npz')]]):
 runtime=p/str(i);options=['--config',str(base),'--defaults',str(repo/'humanoid_retarget_defaults_nr.json'),'--stage','prepare','--dry-run']+extra
 saved=sys.argv;sys.argv=['nr']+options
 try:args=ref.parse_args()
 finally:sys.argv=saved
 config=ref.load_nr_config(args.config,args.defaults);root,key,sequence=ref.resolve_nr_sequence(config,args.data,args.seq_key);expected,_=ref.make_runtime_config(config,root,key,sequence,runtime,args)
 actual=json.loads(subprocess.check_output([str(binary),str(repo),str(runtime)]+options,text=True))
 assert expected==actual,(i,[(k,expected.get(k),actual.get(k)) for k in set(expected)|set(actual) if expected.get(k)!=actual.get(k)])
 print(json.dumps(dict(case=i,exact=True)),flush=True)
