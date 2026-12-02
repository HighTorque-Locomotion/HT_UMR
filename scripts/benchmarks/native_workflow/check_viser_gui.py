"""Execute the original UMR GUI initialization AST and compare all wire messages."""
import ast,copy,json,sys,subprocess,types
from pathlib import Path
import viser
import asyncio
from viser.infra._async_message_buffer import AsyncMessageBuffer
binary,repo,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
tree=ast.parse((repo/'scripts/viser_mujoco_viewer.py').read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_viser_viewer')
a=next(i for i,n in enumerate(run.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='add_markdown')
b=next(i for i,n in enumerate(run.body) if isinstance(n,ast.FunctionDef) and n.name=='current_camera_target')
keyboard=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_install_keyboard_shortcuts')
code=compile(ast.Module(body=copy.deepcopy(run.body[a:b])+[copy.deepcopy(keyboard)],type_ignores=[]),'original_gui','exec')
keys=dict(play='play_button',reset='reset_button',step_back='step_back_button',step_forward='step_forward_button',seek_back='seek_back_button',seek_forward='seek_forward_button',camera='camera_button',snapshot='snapshot_button',record='record_button')
reports=[]
for case in range(32):
 request=dict(buffered=case>=16,preceding_panels=case,title='UMR 测试 & <clip>',frames=1 if case==0 else 3945,fps=29.97,playing=bool(case&1),loop=bool(case&2),follow=bool(case&4),updates=[dict(key='play',property='label',value='Play (Space)'),dict(key='play',property='label',value='Play (Space)'),dict(key='frame',property='value',value=0),dict(key='frame',property='value',value=12),dict(key='loop',property='value',value=False),dict(key='camera',property='color',value=None)])
 if case%16>=8:request['updates']=[]
 server=viser.ViserServer(host='127.0.0.1',port=0);captured=[];event_loop=asyncio.new_event_loop();buffer=AsyncMessageBuffer(event_loop,True);server._websock_server.queue_message=buffer.push if request['buffered'] else captured.append
 env=dict(server=server,title=request['title'],frame_count=request['frames'],fps=request['fps'],state=dict(playing=request['playing'],follow_camera=request['follow']),args=types.SimpleNamespace(loop=request['loop']),CAMERA_ACTIVE_COLOR=(51,122,184))
 try:
  exec(code,env);env['_install_keyboard_shortcuts'](server,{k:env[v]._impl.uuid for k,v in keys.items()})
  handles={**{k:env[v] for k,v in keys.items()},'frame':env['frame_slider'],'loop':env['loop_checkbox']}
  for u in request['updates']:setattr(handles[u['key']],u['property'],u['value'])
  expected=[m.as_serializable_dict([]) for m in (buffer.message_from_id.values() if request['buffered'] else captured)]
 finally:server.stop();event_loop.close()
 req=out/f'{case}.json';req.write_text(json.dumps(request));dest=out/f'{case}_native.json';subprocess.run([str(binary.resolve()),str(req),str(dest)],check=True);actual=json.loads(dest.read_text())
 def normalize(messages):
  s=json.dumps(messages);ids={}
  for m in messages:
   if m['type']!='GuiUpdateMessage':ids.setdefault(m['uuid'],f'ID{len(ids):03d}')
  for uid,name in ids.items():s=s.replace(uid,name)
  return json.loads(s)
 actual,expected=normalize(actual),normalize(expected)
 assert len(actual)==len(expected),(case,len(actual),len(expected))
 for i,(a,b) in enumerate(zip(actual,expected)):assert a==b,(case,i,a,b)
 reports.append(dict(case=case,messages=len(actual),all_fields_exact_except_random_uuid=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
