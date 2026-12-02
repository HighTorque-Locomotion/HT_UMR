"""Offline argparse differential cases for the native visualization entrypoint."""
import sys, json, subprocess
from pathlib import Path
binary, repo, directory = map(Path, sys.argv[1:])
binary=binary.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'))
import visualize_robot_retarget_result as ref
ref.DEFAULT_RESULT=Path('/fixture/output/pipluspro_retarget/smpl_motion_pipluspro.npz')
cases=[[], ['--result','output/pipluspro_retarget/smpl_motion_pipluspro.npz'], ['--source-slot-offset','-1','0.2','3'], ['--robot-object-offset','1','2','3','--play','--no-loop'],
       ['--record-video','/tmp/a.mp4','--record-fps','29.97','--start','3','--end','80'],
       ['--camera-mode','fixed-robot-smpl-midpoint','--no-lock-camera','--show-source-slots'],
       ['--viewer-backend','viser','--viser-port','8081','--ghost-trail'],
       ['--all-smpl-point-offset','1','2','3','--source-object-offset','4','5','6'],
       ['--source-slot-offset','1','2'], ['--source-slot-offset=1','2','3'],
       ['--camera-mode','wrong'], ['--record-width','bad'], ['--unknown'],
       ['--source-slot-offset','-1e-3','0','0']]
reports=[]
for args in cases:
    sys.argv=['oracle',*args]
    try:
        expected=vars(ref.parse_args());ok=True
    except SystemExit:
        ok=False
    actual=subprocess.run([str(binary),*args],text=True,capture_output=True)
    assert ok==(actual.returncode==0),(args,ok,actual.stderr)
    if ok:
        expected={k:str(v) if isinstance(v,Path) else list(v) if isinstance(v,tuple) else v for k,v in expected.items()}
        got=json.loads(actual.stdout)
        assert got==expected,(args,[(k,expected.get(k),got.get(k)) for k in expected if expected.get(k)!=got.get(k)])
    reports.append(dict(args=args,accepted=ok,match=True))
(directory/'report.json').write_text(json.dumps(reports,indent=2))
print(json.dumps(dict(cases=len(reports),all_match=True)))
