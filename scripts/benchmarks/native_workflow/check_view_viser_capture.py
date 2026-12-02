"""Exercise original and native interactive viewers through the real websocket protocol."""
import os,sys,json,time,subprocess,struct,types
from pathlib import Path
if len(sys.argv)>1 and sys.argv[1]=='--oracle':
 import numpy as np,mujoco,viser
 repo,xml,motion,port,stop=map(Path,sys.argv[2:7]);sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
 from viser_mujoco_viewer import run_viser_viewer
 sys.argv=['oracle','--paused','--viser-host','127.0.0.1','--viser-port','0','--record-width','96','--record-height','64','--record-fps','23.976'];args=ref.parse_args();q=np.load(motion)['qpos'];model=mujoco.MjModel.from_xml_path(str(xml));ref.normalize_loaded_model_scene(model);ref.configure_collision_geom_rendering(args,model);data=mujoco.MjData(model)
 def wait(self):
  port.write_text(str(self.get_port()))
  while not stop.exists():time.sleep(.01)
 viser.ViserServer.sleep_forever=wait
 if os.environ.get('UMR_CAPTURE_FOLDER'):
  sys.argv+=['--result-dir',str(motion.parent),'--robot-xml',str(xml),'--viewer-backend','viser']
  ref.main();sys.exit(0)
 def frame(i):data.qpos[:]=q[i];mujoco.mj_forward(model,data)
 look=ref.fixed_camera_lookat(args,q,None);distance=ref.fixed_camera_distance(args,q,None,look)
 run_viser_viewer(args=args,model=model,data=data,frame_count=len(q),fps=30.,set_frame=frame,source_overlay=None,robot_overlay=None,ground_overlay=None,fixed_lookat=look,fixed_distance=distance,camera_lookat=lambda i:ref.camera_frame_lookat(args,data,None,i,look),title=args.viser_label)
 sys.exit(0)
import numpy as np,mujoco,msgspec,zstandard,io,re,hashlib
from PIL import Image
from websockets.sync.client import connect
binary,repo,native_root,out=map(Path,sys.argv[1:]);out=out.resolve();out.mkdir(parents=True,exist_ok=False)
xml=out/'model.xml';xml.write_text('<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom type="box" size=".1 .2 .3"/></body></worldbody></mujoco>')
model=mujoco.MjModel.from_xml_path(str(xml));q=np.tile(model.qpos0,(7,1));q[:,0]=np.arange(7)*.07;motion=out/'motion.npz';np.savez(motion,qpos=q)
def decode(data):
 n,c=struct.unpack('<QQ',data[:16]);v=msgspec.msgpack.decode(zstandard.ZstdDecompressor().decompress(data[16:16+c]));buffers=[];offset=16+c
 for size in v['binaryBufferLengths']:
  offset+=(-offset)%8;buffers.append(data[offset:offset+size]);offset+=size
 def visit(x):
  if isinstance(x,dict):
   if '__binary_index' in x:return buffers[x['__binary_index']]
   return {k:visit(v) for k,v in x.items()}
  if isinstance(x,list):return [visit(v) for v in x]
  return x
 return visit(v['messages'])
def drain(ws):
 result=[]
 while True:
  try:result+=decode(ws.recv(timeout=.15))
  except TimeoutError:return result
camera=dict(type='ViewerCameraMessage',wxyz=[1.,0.,0.,0.],position=[3.,4.,5.],fov=1.2,near=.01,far=1000.,image_height=600,image_width=800,look_at=[0.,0.,1.],up_direction=[0.,0.,1.])
def payload(request,index,mode):
 if mode=='failure' or (mode=='fallback' and index<2):return b''
 w,h=request['width'],request['height'];a=np.empty((h,w,4 if request['format']=='image/png' else 3),np.uint8);x=np.arange(w,dtype=np.uint32);y=np.arange(h,dtype=np.uint32)[:,None]
 for c in range(a.shape[2]):a[:,:,c]=(x*(c+3)+y*(c+1)+index*23)%256
 f=io.BytesIO();Image.fromarray(a).save(f,format='PNG' if request['format']=='image/png' else 'JPEG',quality=80);return f.getvalue()
def normalize(messages,labels):
 ids={v:k for k,v in labels.items()};out=[]
 for m in messages:
  m=dict(m)
  for key in ('uuid','transfer_uuid','render_uuid'):
   if key in m:m[key]=ids.get(m[key],key.upper())
  def norm(x):
   if isinstance(x,str):return re.sub(r'(umr_snapshot|umr_recording|motion)_\d{8}_\d{6}',r'\1_TIME',x)
   if isinstance(x,bytes):return {'size':len(x),'sha256':hashlib.sha256(x).hexdigest()}
   if isinstance(x,dict):return {k:norm(v) for k,v in x.items()}
   if isinstance(x,list):return [norm(v) for v in x]
   return x
  out.append(norm(m))
 return out
reports=[];processes=[];sockets=[]
try:
 for native in (False,True):
  folder=out/('native' if native else 'reference');folder.mkdir();log=(folder/'log').open('w')
  command=[str(binary.resolve()),str(xml),str(motion),str(native_root),'--record-width','96','--record-height','64','--record-fps','23.976'] if native else [sys.executable,__file__,'--oracle',str(repo),str(xml),str(motion),str(folder/'port'),str(folder/'stop')]
  if native and os.environ.get('UMR_CAPTURE_FOLDER'):
   command=[str(binary.resolve()),'view','--root',str(native_root),'--result-dir',str(out),'--robot-xml',str(xml),'--viewer-backend','viser','--paused','--viser-host','127.0.0.1','--viser-port','0','--record-width','96','--record-height','64','--record-fps','23.976']
  process=subprocess.Popen(command,stdout=log,stderr=log,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','UMR_VISER_TEST_PORT':str(folder/'port'),'UMR_VISER_TEST_STOP':str(folder/'stop')});processes.append((process,folder,log))
  deadline=time.monotonic()+30
  while not (folder/'port').exists():
   assert process.poll() is None,(folder,(folder/'log').read_text());assert time.monotonic()<deadline;time.sleep(.02)
  ws=connect(f'ws://127.0.0.1:{(folder/"port").read_text()}',subprotocols=['viser-v1.1.1'],compression=None,max_size=64*1024*1024);sockets.append(ws)
 labels=[]
 for ws in sockets:
  initial=drain(ws);labels.append({m['props']['label']:m['uuid'] for m in initial if m['type'] in ('GuiButtonMessage','GuiSliderMessage','GuiCheckboxMessage')});ws.send(msgspec.msgpack.encode(camera));drain(ws)
 def click(i,label):
  if os.environ.get('UMR_CAPTURE_FOLDER') and label=='Next (D)':label='Next frame (D)'
  sockets[i].send(msgspec.msgpack.encode(dict(type='GuiUpdateMessage',uuid=labels[i][label],updates=dict(value=True))))
 def capture(i,mode,stop_when):
  messages=[];renders=0;deadline=time.monotonic()+45
  while not stop_when(messages):
   assert time.monotonic()<deadline,(i,mode,normalize(messages,labels[i]));batch=decode(sockets[i].recv(timeout=20));messages+=batch
   for m in batch:
    if m['type']=='GetRenderRequestMessage':
     sockets[i].send(msgspec.msgpack.encode(dict(type='GetRenderResponseMessage',render_uuid=m['render_uuid'],payload=payload(m,renders,mode))));renders+=1
  messages+=drain(sockets[i]);return messages
 def compare(stage,values):
  a,b=[normalize(values[i],labels[i]) for i in range(2)];(out/(stage+'_reference.json')).write_text(json.dumps(a,indent=2));(out/(stage+'_native.json')).write_text(json.dumps(b,indent=2))
  # Public GUI and private download producers are independent in Viser; compare
  # their ordered streams separately, without imposing a cross-producer order.
  def streams(ms):
   # GUI property updates coalesce at the asynchronous 60 Hz sender. A very
   # short FFmpeg finalizer can replace the transient 'Finishing' label before
   # the reference sends it. Require identical final properties, while keeping
   # every render request, scene update, notification and file byte ordered.
   gui={}
   for m in ms:
    if m['type']=='GuiUpdateMessage':gui.setdefault(m['uuid'],{}).update(m['updates'])
   return [gui,[m for m in ms if not m['type'].startswith('Gui')]]
  assert streams(a)==streams(b),(stage,a,b);reports.append(dict(stage=stage,messages=len(a),exact=True))
 for mode in ('success','fallback','failure'):
  values=[]
  for i in range(2):
   click(i,'Snapshot (Ctrl/Cmd+P)');values.append(capture(i,mode,lambda ms:any(m['type']=='NotificationShowMessage' for m in ms)))
  compare('snapshot_'+mode,values)
 values=[]
 for i in range(2):
  click(i,'Record screen (Ctrl+V)');values.append(capture(i,'success',lambda ms:any(m['type']=='NotificationShowMessage' for m in ms)))
 compare('record_start',values)
 values=[]
 for i in range(2):
  click(i,'Next (D)');values.append(capture(i,'success',lambda ms:any(m['type']=='GetRenderRequestMessage' for m in ms)))
 compare('record_next',values)
 values=[]
 for i in range(2):
  click(i,'Record screen (Ctrl+V)');values.append(capture(i,'success',lambda ms:any(m['type']=='FileTransferPart' for m in ms)))
 compare('record_stop',values)
 # Hold a snapshot reply while a record callback competes for the render slot.
 # This exercises the state-lock/render-lock ordering through actual sockets.
 values=[]
 for i in range(2):
  click(i,'Snapshot (Ctrl/Cmd+P)');pending=[]
  while not any(m['type']=='GetRenderRequestMessage' for m in pending):pending+=decode(sockets[i].recv(timeout=10))
  request=next(m for m in pending if m['type']=='GetRenderRequestMessage')
  click(i,'Record screen (Ctrl+V)');time.sleep(.1)
  sockets[i].send(msgspec.msgpack.encode(dict(type='GetRenderResponseMessage',render_uuid=request['render_uuid'],payload=payload(request,0,'success'))))
  rest=capture(i,'success',lambda ms:sum(m['type']=='NotificationShowMessage' for m in ms)>=2)
  combined=pending+rest
  # Snapshot encoding can finish before or after the record-start notice.
  titles=sorted(m['props']['title'] for m in combined if m['type']=='NotificationShowMessage')
  assert titles==['Recording started','Snapshot ready'],(i,titles)
  assert sum(m['type']=='GetRenderRequestMessage' for m in combined)==2
  click(i,'Record screen (Ctrl+V)');capture(i,'success',lambda ms:any(m['type']=='FileTransferPart' for m in ms))
  values.append(dict(titles=titles,requests=2))
 assert values[0]==values[1];reports.append(dict(stage='concurrent_snapshot_record',outcomes=values,completed=True))
 # Disconnect an outstanding render request; both servers must remain usable.
 for i in range(2):
  click(i,'Snapshot (Ctrl/Cmd+P)');pending=[]
  while not any(m['type']=='GetRenderRequestMessage' for m in pending):pending+=decode(sockets[i].recv(timeout=10))
  sockets[i].close();process,folder,_=processes[i]
  sockets[i]=connect(f'ws://127.0.0.1:{(folder/"port").read_text()}',subprotocols=['viser-v1.1.1'],compression=None,max_size=64*1024*1024)
  drain(sockets[i]);sockets[i].send(msgspec.msgpack.encode(camera));drain(sockets[i]);click(i,'Next (D)');reply=drain(sockets[i]);assert any(m['type']=='SetPositionMessage' for m in reply),(i,reply)
  assert process.poll() is None
 reports.append(dict(stage='disconnect_pending_render_reconnect',servers_usable=True))
 (out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
finally:
 for ws in sockets:ws.close()
 for process,folder,log in processes:
  (folder/'stop').touch()
  try:process.wait(timeout=15)
  except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=5)
  log.close()
