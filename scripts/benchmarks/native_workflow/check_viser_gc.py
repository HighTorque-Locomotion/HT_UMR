"""Compare native message coalescing with installed Viser's original buffer."""
import asyncio, json, subprocess, sys
from pathlib import Path
from viser import _messages as messages
from viser.infra._async_message_buffer import AsyncMessageBuffer
binary, out = map(Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=False)
loop = asyncio.new_event_loop(); buffer = AsyncMessageBuffer(loop, True)
events = []; expected = []; payloads = {}
def push(kind, **kw):
    payload = dict(type=kind, **kw)
    message = object.__new__(getattr(messages, kind))
    for k,v in kw.items(): object.__setattr__(message,k,v)
    payloads[id(message)] = payload
    buffer.push(message); events.append(dict(message=payload)); snapshot()
def snapshot():
    expected.append([dict(id=i, key=m.redundancy_key() if type(m).__name__!='RunJavascriptMessage' else f'unique:{i}', message=payloads[id(m)]) for i,m in buffer.message_from_id.items()])
import types,viser
server=object.__new__(viser.ViserServer);server._websock_server=types.SimpleNamespace(_broadcast_buffer=buffer)
def gc(floor,force=False):
 buffer.generator_cursors={} if floor is None else {1:floor,2:floor+100}
 viser.ViserServer._run_garbage_collector(server,force)
 events.append(dict(op='gc',floor=floor,force=force));snapshot()
for j in range(6):
 for name in ('/parent','/parent/child'):
  push('FrameMessage',name=name)
  push('SetPositionMessage',name=name,position=[j,0,0],owner='')
  push('RemoveSceneNodeMessage',name=name)
  push('SetPositionMessage',name=name,position=[j+1,0,0],owner='')
 push('GuiButtonMessage',uuid=str(j));push('GuiRemoveMessage',uuid=str(j));push('GuiUpdateMessage',uuid=str(j),updates={'value':True})
 gc(-1);gc(buffer.message_counter-3);gc(None)
 push('FrameMessage',name='/replaced');push('RemoveSceneNodeMessage',name='/replaced');push('FrameMessage',name='/replaced');gc(None)
 push('RemoveSceneNodeMessage',name='/force');gc(-1,True)
request=out/'request.json';request.write_text(json.dumps(events));result=out/'native.json'
subprocess.run([str(binary.resolve()),str(request),str(result)],check=True)
actual=json.loads(result.read_text())
for i,(a,b) in enumerate(zip(actual,expected)):assert a==b,(i,a,b)
assert len(actual)==len(expected)
report=dict(events=len(events),all_buffer_states_and_keys_exact=True)
(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
loop.close()
