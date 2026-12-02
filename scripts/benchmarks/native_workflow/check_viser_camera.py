"""Differential oracle using original UMR camera functions, without browser timing."""
import ast,copy,contextlib,json,sys,subprocess,types
from pathlib import Path
import numpy as np
binary,repo,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
tree=ast.parse((repo/'scripts/viser_mujoco_viewer.py').read_text());names={'_camera_position','current_camera_target','reset_nonroot_camera','update_follow_transform','_camera_update'};nodes=[]
for n in ast.walk(tree):
 if isinstance(n,ast.FunctionDef) and n.name in names:
  n=copy.deepcopy(n);n.decorator_list=[];nodes.append(n)
code=compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'original_camera','exec');reports=[]
for case in range(24):
 mode=('root','midpoint','source-midpoint')[case%3];smooth=(-.1,0,.3,.95,1.,2.)[case%6]
 lookat=np.array([.13,-.7,1.2]);args=types.SimpleNamespace(camera_mode=mode,camera_smooth=smooth);world=types.SimpleNamespace(position=None);goal=None
 state=dict(camera_client=None,camera_target=lookat.copy(),follow_anchor=lookat.copy(),world_offset=np.zeros(3),follow_camera=bool(case%2),frame=0)
 env=dict(np=np,state=state,state_lock=contextlib.nullcontext(),args=args,world_handle=world,initial_lookat=lookat,camera_button=types.SimpleNamespace(label='',color=None),CAMERA_ACTIVE_COLOR=(51,122,184),draw_frame=lambda frame:None,camera_lookat=lambda frame:goal)
 exec(code,env);distance=2.3+case*.123;azimuth=-137.3+case*27.31;elevation=-21.7+case*1.71;env['initial_position']=env['_camera_position'](lookat,distance,azimuth,elevation)
 events=[];expected=[]
 for i in range(120):
  e=dict(reset=i%17==0,toggle=i%13==0,goal=None if i%7==0 else [i*.132,np.sin(i),np.cos(i)])
  if i%11==0:
   e['client']=None if i%22==0 else dict(position=[3.,4.,5.],look_at=[i*.01,-.3,.8],up_direction=[0,1,0])
   state['camera_client']=None if e['client'] is None else types.SimpleNamespace(camera=types.SimpleNamespace(**{k:np.asarray(v) for k,v in e['client'].items()}))
  if e['toggle']:env['_camera_update'](types.SimpleNamespace(client=None))
  goal=e['goal'];target=env['current_camera_target'](0,reset=e['reset']) if state['follow_camera'] else None;env['update_follow_transform'](target)
  client=state['camera_client'];expected.append(dict(position=env['initial_position'].tolist(),target=state['camera_target'].tolist(),anchor=state['follow_anchor'].tolist(),offset=state['world_offset'].tolist(),world=world.position.tolist(),follow=state['follow_camera'],client=None if client is None else {k:getattr(client.camera,k).tolist() for k in ('position','look_at','up_direction')}));events.append(e)
 req=out/f'{case}.json';req.write_text(json.dumps(dict(lookat=lookat.tolist(),distance=distance,azimuth=azimuth,elevation=elevation,mode=mode,smooth=smooth,follow=bool(case%2),events=events)));dest=out/f'{case}_native.json';subprocess.run([str(binary.resolve()),str(req),str(dest)],check=True);actual=json.loads(dest.read_text())
 for i,(a,b) in enumerate(zip(actual,expected)):assert a==b,(case,i,a,b)
 reports.append(dict(case=case,mode=mode,smooth=smooth,events=120,all_camera_and_world_states_exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
