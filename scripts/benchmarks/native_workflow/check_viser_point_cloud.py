"""Compare mutable overlay handles and reconnect snapshots with original Viser."""
import asyncio,json,sys,subprocess
from pathlib import Path
import numpy as np,viser
from viser.infra._async_message_buffer import AsyncMessageBuffer
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);reports=[]
for visible in (False,True):
 fields={};points=np.array([[.1,.2,.3],[0,0,0]],np.float32);colors=np.array([[12,34,56],[9,8,7]],np.uint8)
 for i in range(7):
  p=points.copy();c=colors.copy()
  if i in (2,3):p[0,0]=np.nan
  if i==4:p=np.empty((0,3),np.float32);c=np.empty((0,3),np.uint8)
  if i==5:p[1,0]=-0.
  if i==6:p+=.125;c+=3
  fields[f'points{i}']=p;fields[f'colors{i}']=c
 s=viser.ViserServer(host='127.0.0.1',port=0);loop=asyncio.new_event_loop();buffer=AsyncMessageBuffer(loop,True);captured=[]
 def queue(m):captured.append(m);buffer.push(m)
 s._websock_server.queue_message=queue
 def snapshot(messages):
  buffers=[];messages=[m.as_serializable_dict(buffers) for m in messages];return json.loads(json.dumps(dict(messages=messages,buffers=[list(bytes(x)) for x in buffers])))
 try:
  h=s.scene.add_point_cloud('/world/points',points=fields['points0'],colors=fields['colors0'],point_size=.013,point_shape='circle',point_shading='gradient',precision='float32',visible=visible);expected=[snapshot(captured)]
  for i in range(1,7):
   captured.clear();h.points=fields[f'points{i}'];h.colors=fields[f'colors{i}'];h.visible=i%2==0;expected.append(snapshot(captured))
  expected.append(snapshot(buffer.message_from_id.values()))
 finally:s.stop();loop.close()
 req=out/f'{visible}.npz';np.savez(req,**fields);dest=out/f'{visible}.json';subprocess.run([str(binary.resolve()),str(req),str(dest),str(visible).lower()],check=True);actual=json.loads(dest.read_text())
 for i,(a,b) in enumerate(zip(actual,expected)):assert a==b,(visible,i,a,b)
 reports.append(dict(initial_visible=visible,update_frames=6,replay=True,all_message_fields_and_bytes_exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
