"""Original/native viewer entrypoint and pipeline stage behavior (offline oracle)."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
binary, repo, fixture, directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
with np.load(fixture,allow_pickle=True) as z: fields={k:z[k] for k in z.files}
for name, q in [('normal',fields['qpos']),('wide',np.pad(fields['qpos'],((0,0),(0,2)))),('narrow',fields['qpos'][:,:3]),('vector',fields['qpos'][0])]:
    np.savez(directory/f'{name}.npz',**{**fields,'qpos':q})
cases=[('normal',['--dry-run']),('normal',['--dry-run','--start','2','--end','6']),('wide',['--dry-run']),('narrow',['--dry-run']),('vector',['--dry-run']),('normal',['--dry-run','--start','99999']),('absent',['--dry-run']),('normal',['--record-video',str(directory/'clip.mp4'),'--record-width','320','--record-height','240','--start','2','--end','6','--record-fps','24']),('normal',['--record-video',str(directory/'bad.mp4'),'--record-width','0'])]
reports=[]
for i,(name,args) in enumerate(cases):
    statuses=[]
    for label,cmd in [('reference',[sys.executable,str(repo/'scripts/visualize_robot_retarget_result.py')]),('native',[str(binary),'view','--root',str(repo)])]:
        with (directory/f'{i}_{label}.log').open('w') as f:
            p=subprocess.run(cmd+['--result',str(directory/f'{name}.npz'),*args],stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'MUJOCO_GL':'egl'})
        statuses.append(p.returncode)
        if i==7 and p.returncode==0:
            (directory/'clip.mp4').rename(directory/f'{label}.mp4')
    assert (statuses[0]==0)==(statuses[1]==0),(i,statuses)
    reports.append(dict(case=i,input=name,args=args,statuses=statuses))
# Pipeline stage must route through the same parsed viewer options, including
# negative booleans, without invoking the Python viewer from native execution.
c=json.loads((directory.parent/'shared_full_config/config.json').read_text())
c['view']={'enabled':True,'dry_run':True,'extra_args':{'result':str(directory/'normal.npz'),'show_robot_slots':False,'source_slot_offset':[-1.,0.,0.]}}
config=directory/'pipeline.json';config.write_text(json.dumps(c))
for label,cmd in [('reference',[sys.executable,str(repo/'scripts/humanoid_retarget_pipeline.py')]),('native',[str(binary),'pipeline','--root',str(repo)])]:
    with (directory/f'pipeline_{label}.log').open('w') as f:
        p=subprocess.run(cmd+['--config',str(config),'--stage','view'],stdout=f,stderr=subprocess.STDOUT)
    assert p.returncode==0,(label,(directory/f'pipeline_{label}.log').read_text()[-2000:])
(directory/'report.json').write_text(json.dumps(dict(cases=reports,pipeline_view_dry_run=True,pixel_equality_claim=False),indent=2))
print(json.dumps(dict(cases=len(cases),pipeline=True)))
