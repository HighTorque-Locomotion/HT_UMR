"""Execute the original playback-loop AST one iteration at a time as oracle."""
import ast,copy,contextlib,json,sys,subprocess,types
from pathlib import Path
binary,repo,out=map(Path,sys.argv[1:]);binary=binary.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=False)
tree=ast.parse((repo/'scripts/viser_mujoco_viewer.py').read_text());node=copy.deepcopy(next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='playback_loop'));loop=next(n for n in node.body if isinstance(n,ast.While));loop.body.insert(0,ast.Expr(value=ast.Yield(value=ast.Constant(None))));code=compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'original_playback_loop','exec')
reports=[];case=0
for count,fps in ((1,3.5),(7,29.97),(120,120.)):
 for rate in (False,True):
  for looping in (False,True):
   state=dict(frame=0,playing=False,speed=1.,loop=looping,recording=False,record_stopping=False,playback_clock_reset=False);initial=copy.deepcopy(state);clock=iter([0.]);waits=[];draws=[];button=types.SimpleNamespace(label='Play (Space)')
   def draw(frame):state['frame']=frame;draws.append(frame)
   stop=types.SimpleNamespace(is_set=lambda:False,wait=lambda seconds:waits.append(seconds))
   env=dict(state=state,state_lock=contextlib.nullcontext(),stop_event=stop,play_button=button,frame_count=count,fps=fps,args=types.SimpleNamespace(rate_limit=rate),draw_frame=draw,time=types.SimpleNamespace(monotonic=lambda:next(clock)))
   exec(code,env);generator=env['playback_loop']();next(generator);events=[];expected=[];now=0.
   for i in range(200):
    now+=[.001,.02,.1,.5][i%4];after=now+(.08 if i%13==0 else .001);patch={}
    if i%17==0:patch['playing']=not state['playing']
    if i%19==0:patch['speed']=[.1,1.,2.7,4.][(i//19)%4]
    if i%23==0:patch['recording']=not state['recording']
    if i%29==0:patch['record_stopping']=not state['record_stopping']
    if i%31==0:patch['playback_clock_reset']=True
    if i%37==0:patch['frame']=0
    state.update(patch);events.append(dict(now=now,after=after,patch=patch));clock=iter([now,after]);waits.clear();draws.clear();next(generator)
    local=generator.gi_frame.f_locals;timing={k:local[k] for k in ('next_deadline','previous_tick','frame_accumulator','was_playing','scheduled_speed')}
    expected.append(dict(state=copy.deepcopy(state),timing=timing,wait=waits[-1] if waits else 0.,frame=draws[-1] if draws else None,label=button.label))
   request=out/f'{case}.json';request.write_text(json.dumps(dict(state=initial,count=count,fps=fps,rate_limit=rate,events=events)));dest=out/f'{case}_native.json';subprocess.run([str(binary),str(request),str(dest)],check=True);actual=json.loads(dest.read_text())
   assert len(actual)==len(expected)
   for i,(a,b) in enumerate(zip(actual,expected)):assert a==b,(case,i,a,b)
   reports.append(dict(case=case,count=count,fps=fps,rate_limit=rate,loop=looping,iterations=len(events),states_timing_and_decisions_exact=True));case+=1
(out/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
