"""All-mode empty/malformed input and low-DOF dry-run failure timing."""
import sys,json,subprocess
from pathlib import Path
import numpy as np
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
reports=[]
for case in range(7):
 root=directory/str(case);root.mkdir();xml=root/'robot.xml';xml.write_text('<mujoco><worldbody><body name="base"><joint name="hinge"/><geom name="ball" type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
 result=root/'output/g1_retarget/smpl_motion_g1.npz';result.parent.mkdir(parents=True);fields=dict(qpos=np.zeros((2,1)),robot_xml=str(xml))
 if case==1:fields['robot_xml']=str(root/'missing.xml')
 if case==2:del fields['qpos']
 if case==3:fields['qpos']=np.zeros(1)
 if case==4:fields['qpos']=np.zeros((0,1))
 if case:np.savez(result,**fields)
 ref.ROOT=root;ref.ELEMENTS_ROOT=root;ref.ALL_RETARGET_RESULTS=[('g1',result)]
 cli=['--all',*(['--record-video',str(root/'video.mp4')] if case==6 else ['--dry-run'])];sys.argv=['oracle',*cli];args=ref.parse_args()
 try:ref.run_all_mode(args);ok=True
 except Exception as e:ok=False;category=type(e).__name__
 with (root/'native.log').open('w') as log:run=subprocess.run([str(binary),'view','--root',str(root),*cli],stdout=log,stderr=subprocess.STDOUT)
 assert ok==(run.returncode==0),(case,ok,(root/'native.log').read_text())
 reports.append(dict(case=case,success=ok,original_error=None if ok else category,status_matches=True))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
