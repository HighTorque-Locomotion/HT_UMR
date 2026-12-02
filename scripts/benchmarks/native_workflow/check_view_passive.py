"""Compare real passive viewer synchronization states on an isolated X display."""
import json,sys,os,subprocess
from pathlib import Path
import numpy as np,mujoco,mujoco.viewer
binary,repo,xml,input_path,out=map(Path,sys.argv[1:]);binary=binary.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
original=mujoco.viewer.launch_passive
reports=[]
for case,extra in enumerate([[],['--play','--no-rate-limit'],['--play','--no-rate-limit','--no-loop'],['--camera-mode','robot-smpl-midpoint'],['--camera-mode','fixed-robot-smpl-midpoint'],['--no-lock-camera']]):
 p=out/str(case);p.mkdir();rows=[];limit=20;callback=None
 events=[dict(iteration=1,key=ord('D')),dict(iteration=3,key=ord('E')),dict(iteration=5,key=ord('A')),dict(iteration=7,key=ord('Q')),dict(iteration=9,key=ord(' ')),dict(iteration=11,key=ord('F')),dict(iteration=13,key=ord('R')),dict(iteration=15,key=ord('F'))]
 class Handle:
  def __init__(self,inner):object.__setattr__(self,'inner',inner)
  def __getattr__(self,k):return getattr(self.inner,k)
  def __setattr__(self,k,v):setattr(self.inner,k,v)
  def is_running(self):
   if len(rows)>=limit:return False
   for event in events:
    if event['iteration']==len(rows):callback(event['key'])
   return self.inner.is_running()
  def sync(self):
   self.inner.sync();state=sys._getframe(1).f_locals;c=self.inner.cam
   rows.append(dict(frame=state['frame_cursor'],paused=state['paused'],locked=state['lock_camera'],camera=list(c.lookat)+[c.distance,c.azimuth,c.elevation]))
 def launch(*a,**kw):
  global callback
  callback=kw['key_callback'];return Handle(original(*a,**kw))
 mujoco.viewer.launch_passive=launch
 sys.argv=['oracle','--result',str(input_path),'--robot-xml',str(xml),'--viewer-backend','passive',*extra]
 ref.main();assert len(rows)==limit
 # main patches legacy/floor paths before loading, use exactly its XML preparation.
 patched,temp=ref.patch_legacy_xml_paths(xml)
 (p/'events.json').write_text(json.dumps(events));(p/'reference.json').write_text(json.dumps(rows))
 command=([str(binary),'view','--root',str(repo),'--result',str(input_path),'--robot-xml',str(xml),'--viewer-backend','passive',*extra] if binary.name=='umr-native' else [str(binary),str(patched),str(input_path),str(repo),*extra])
 subprocess.run(command,check=True,timeout=45,env={**os.environ,'UMR_VIEW_PASSIVE_TEST_FRAMES':str(limit),'UMR_VIEW_PASSIVE_EVENTS':str(p/'events.json'),'UMR_VIEW_PASSIVE_AUDIT':str(p/'native.json')})
 actual=json.loads((p/'native.json').read_text())
 if temp:Path(temp).unlink(missing_ok=True)
 assert actual==rows,[(i,a,b) for i,(a,b) in enumerate(zip(rows,actual)) if a!=b]
 reports.append(dict(case=case,frames=limit,states_and_camera_exact=True));print(reports[-1],flush=True)
(out/'report.json').write_text(json.dumps(reports,indent=2))
