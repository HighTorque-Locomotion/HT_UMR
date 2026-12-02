"""Pinned Viser same-name replacement: live messages and retained-state purges."""
import json,sys,subprocess
from pathlib import Path
import viser
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
ops=[{'name':n,'position':p,'wxyz':q} for n,p,q in [
 ('root/child',[1,2,3],[.5,.5,.5,.5]),
 ('/root/child',[0,0,0],[1,0,0,0]),
 ('/root/child',[.3,.2,.1],[0,1,0,0]),
 ('/root',[0,0,0],[1,0,0,0]),
 ('/root/child/grandchild',[0,0,0],[1,0,0,0]),
 ('/root/child',[0,0,0],[1,0,0,0])]]
server=viser.ViserServer(host='127.0.0.1',port=0)
captured=[];purges=[];queue=server._websock_server.queue_message
server._websock_server.queue_message=lambda message:(captured.append(message),queue(message))[-1]
buffer=server._websock_server.get_message_buffer();remove=buffer.remove_entity_state_from_buffer
buffer.remove_entity_state_from_buffer=lambda entity,name:(purges.append([len(captured),entity,name]),remove(entity,name))[-1]
try:
 for op in ops:server.scene.add_frame(**op,show_axes=False)
 expected={'messages':[m.as_serializable_dict([]) for m in captured],'purges':purges}
finally:server.stop()
(out/'ops.json').write_text(json.dumps(ops));(out/'reference.json').write_text(json.dumps(expected))
subprocess.run([str(binary),str(out/'ops.json'),str(out/'native.json')],check=True)
actual=json.loads((out/'native.json').read_text());expected=json.loads(json.dumps(expected))
assert actual==expected,(actual,expected)
(out/'report.json').write_text(json.dumps({'exact':True,'operations':len(ops),'messages':len(captured),'replacement_purges':len(purges)},indent=2)+'\n')
print('replacement messages and buffer purges exact',flush=True)
