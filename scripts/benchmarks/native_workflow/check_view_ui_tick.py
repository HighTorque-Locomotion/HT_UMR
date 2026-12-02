"""Replay original GLFW loop timing statements with deterministic time/key input."""
import ast,copy,inspect,json,sys,subprocess,types
from pathlib import Path
import numpy as np
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
function=ast.parse(inspect.getsource(ref.run_glfw_ui_viewer)).body[0]
outer=next(n for n in function.body if isinstance(n,ast.Try) and any(isinstance(x,ast.While) for x in n.body));loop=next(n for n in outer.body if isinstance(n,ast.While));prefix=[]
for n in loop.body:
 if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='set_frame':break
 prefix.append(n)
post=loop.body[-1]
assert isinstance(post,ast.If) and 'rate_limit' in ast.unparse(post.test)
code=compile(ast.fix_missing_locations(ast.Module(body=prefix,type_ignores=[])),'original_tick','exec');end=compile(ast.fix_missing_locations(ast.Module(body=[post],type_ignores=[])),'original_tick_end','exec')
rng=np.random.default_rng(816);reports=[]
for case in range(12):
 count=[1,7,120][case//4];fps=[29.97,2.5,60.][case//4];options=dict(seek_hold_speed=4.,rate_limit=bool(case%2),loop=bool((case//2)%2));ui=dict(paused=False,frame_cursor=0,speed=1.,pulse={},manual_seek=False);timing=dict(last_frame_time=100.,hold_last=100.,hold_accum=0.,playback_accum=0.);initial=copy.deepcopy(ui);events=[];expected=[];now=100.
 env={**vars(ref),'ui':ui,'frame_count':count,'fps':fps,'args':types.SimpleNamespace(**options),'window':None,'last_frame_time':100.,'playback_accum':0.,'hold_state':dict(last=100.,accum=0.)}
 for i in range(100):
  now+=float(rng.choice([-.1,0.,.001,.016,.033,.2,.5]));event=dict(now=now,back=i%11<3,forward=i%13<3,patch={})
  if i%17==0:event['patch'].update(paused=bool(i%34==0))
  if i%19==0:event['patch'].update(frame_cursor=int(rng.integers(count)),manual_seek=True)
  if i%7==0:event['patch']['speed']=float(rng.choice([.1,.2,1.,4.]))
  ui.update(event['patch']);clock=types.SimpleNamespace(time=lambda:now,sleep=lambda _:None);ref.time=clock;env['time']=clock
  env['glfw']=types.SimpleNamespace(KEY_Q=81,KEY_E=69,PRESS=1,get_key=lambda window,key: int(event['back'] if key==81 else event['forward']))
  exec(code,env);cursor=env['frame_cursor']
  if not ui.get('paused',True):exec(end,env)
  expected.append(dict(render_cursor=cursor,ui=copy.deepcopy(ui),timing=dict(last_frame_time=env['last_frame_time'],playback_accum=env['playback_accum'],hold_last=env['hold_state']['last'],hold_accum=env['hold_state']['accum'])))
  events.append(event)
 request=directory/f'{case}.json';request.write_text(json.dumps(dict(ui=initial,timing=timing,options=options,frame_count=count,fps=fps,events=events)));output=directory/f'{case}_native.json'
 subprocess.run([str(binary),str(request),str(output)],check=True);actual=json.loads(output.read_text())
 for i,(a,b) in enumerate(zip(expected,actual)):assert a==b,(case,i,events[i],a,b)
 reports.append(dict(case=case,frames=count,events=len(events),all_states_exact=True))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
