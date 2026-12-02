"""Replay actual original nested GLFW callbacks without creating a window."""
import ast,copy,inspect,json,sys,subprocess
from pathlib import Path
import numpy as np,glfw
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
function=ast.parse(inspect.getsource(ref.run_glfw_ui_viewer)).body[0]
definitions=[n for n in function.body if isinstance(n,ast.FunctionDef) and n.name in ['clear_ghosts','handle_control_press','key_callback']]
code=compile(ast.fix_missing_locations(ast.Module(body=definitions,type_ignores=[])),'original_callbacks','exec')
reports=[]
def normalize(state):
 result=copy.deepcopy(state)
 if 'ghost_frame_set' in result:result['ghost_frame_set']=sorted(result['ghost_frame_set'])
 for item in result.get('ghosts',[]):item['qpos']=np.asarray(item['qpos']).tolist()
 return result
for case,(count,fps) in enumerate([(120,30.),(1,29.97),(7,2.5),(73,3.5)]):
 ui=dict(paused=True,frame_cursor=0,speed=1.,speed_min=.1,speed_max=4.,lock_camera=True,ghost_enabled=False,ghost_interval_seconds=1.,ghosts=[],ghost_frame_set=set(),last_ghost_sample_frame=None,pulse={})
 initial=normalize(ui);events=[]
 keys=[(k,a,m) for k,a,m in [(32,1,0),(ord('E'),1,0),(ord('Q'),2,0),(ord('A'),2,0),(ord('D'),1,0),(ord('G'),1,0),(ord('G'),2,0),(ord('F'),1,0),(ord('P'),1,2),(ord('V'),1,2),(ord('P'),2,2),(ord('R'),0,0)]]
 keys += [(ord('['),2,0)]*16+[(ord(']'),2,0)]*22
 for k,a,m in keys:events.append(dict(kind='key',key=k,action=a,mods=m))
 for name in ['play','reset','seek_forward','seek_back','camera_lock','ghost_toggle','snapshot','record','source','robot','ground']:
  events.append(dict(kind='control',name=name,control=dict(available=True,key='show_'+name,rect=[10.,20.,100.,8.]),x=55.))
 for x in [-10.,10.,35.,60.,110.,150.]:
  for name in ['frame_slider','ghost_interval_slider']:events.append(dict(kind='control',name=name,control=dict(rect=[10.,20.,100.,8.]),x=x))
 # Enable ghost sampling deterministically after prior toggles.
 events += [dict(kind='control',name='play',control={},x=0.),dict(kind='control',name='ghost_toggle',control={},x=0.)]
 events.append(dict(kind='control',name='ghost_interval_slider',control=dict(rect=[10.,20.,100.,8.]),x=10.))
 for i in [min(v,count-1) for v in [0,1,2,0,count-1,1,count-1]]:events.append(dict(kind='ghost',frame=i,qpos=[float(i),-.0,1.,1.,0.,0.,0.]))
 events += [dict(kind='key',key=ord('C'),action=1,mods=0)]
 expected=[];env={**vars(ref),'ui':ui,'frame_count':count,'one_second_frames':max(1,round(fps)),'glfw':glfw};exec(code,env)
 for i,event in enumerate(events):
  event['now']=100.+i*.03;ref.time.time=lambda now=event['now']:now
  if event['kind']=='key':env['key_callback'](None,event['key'],0,event['action'],event['mods'])
  elif event['kind']=='control':env['handle_control_press'](event['name'],event['control'],event['x'])
  else:
   q=np.zeros((count,7));q[event['frame']]=event['qpos'];ref.add_ghost_sample(ui,q,event['frame'],fps)
  expected.append(normalize(ui))
 request=directory/f'{case}.json';request.write_text(json.dumps(dict(ui=initial,frame_count=count,fps=fps,events=events)))
 output=directory/f'{case}_native.json';subprocess.run([str(binary),str(request),str(output)],check=True)
 actual=json.loads(output.read_text())
 for i,(a,b) in enumerate(zip(expected,actual)):
  b=normalize(b);assert a==b,(case,i,events[i],[(k,a.get(k),b.get(k)) for k in a.keys()|b.keys() if a.get(k)!=b.get(k)])
 reports.append(dict(case=case,events=len(events),all_states_exact=True))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
