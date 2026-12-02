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
for j in range(4):
    for name in ('/world/a','/world/b'):
        push('FrameMessage',name=name)
        for i in range(3):
            push('SetPositionMessage',name=name,position=[i,j,0],owner='')
            push('SetOrientationMessage',name=name,wxyz=[1,0,0,0],owner='')
            push('SceneNodeUpdateMessage',name=name,updates={'visible':True,'scale':i},owner='')
            push('SceneNodeUpdateMessage',name=name,updates={'scale':i,'visible':False},owner='')
            push('SceneNodeUpdateMessage',name=name,updates={'visible':True},owner='')
        push('RemoveSceneNodeMessage',name=name)
        push('FrameMessage',name=name)
    for uid in ('a','b'):
        push('GuiButtonMessage',uuid=uid)
        push('GuiUpdateMessage',uuid=uid,updates={'value':True})
        push('GuiUpdateMessage',uuid=uid,updates={'disabled':False})
        push('GuiRemoveMessage',uuid=uid)
    for i in range(3):
        push('SetBonePositionMessage',name='/world/a',bone_index=i,position=[0,0,0])
        push('FileTransferPart',transfer_uuid='transfer',part_index=i,content='fixture')
        push('FileTransferPartAck',transfer_uuid='transfer',transferred_bytes=i)
        push('GetRenderRequestMessage',render_uuid=str(i))
    push('RunJavascriptMessage',source='void 0')
    push('ScenePointerEnableMessage',event_type='click')
    buffer.remove_entity_state_from_buffer('scene','/world/a')
    events.append(dict(entity='scene',id='/world/a'));snapshot()
request=out/'request.json';request.write_text(json.dumps(events));result=out/'native.json'
subprocess.run([str(binary.resolve()),str(request),str(result)],check=True)
actual=json.loads(result.read_text())
for i,(a,b) in enumerate(zip(actual,expected)):assert a==b,(i,a,b)
assert len(actual)==len(expected)
report=dict(events=len(events),all_buffer_states_and_keys_exact=True)
(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
loop.close()
