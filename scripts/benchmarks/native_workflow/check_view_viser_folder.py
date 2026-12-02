"""Actual folder browser protocol oracle: refresh, switch, remove and replay."""
import os,sys,json,time,subprocess,struct
from pathlib import Path
if len(sys.argv)>1 and sys.argv[1]=='--oracle':
 repo,folder,port,stop=map(Path,sys.argv[2:]);sys.path.insert(0,str(repo/'scripts'));import viser,visualize_robot_retarget_result as ref
 def wait(self):
  port.write_text(str(self.get_port()))
  while not stop.exists():time.sleep(.01)
 viser.ViserServer.sleep_forever=wait
 sys.argv=['oracle','--result-dir',str(folder),'--viewer-backend','viser','--paused','--viser-host','127.0.0.1','--viser-port','0','--show-source-slots','--show-robot-slots','--show-ground-contact-map'];ref.main();sys.exit(0)
import numpy as np,mujoco,msgspec,zstandard
from websockets.sync.client import connect
binary,repo,native_root,out=map(Path,sys.argv[1:]);out=out.resolve();out.mkdir(parents=True,exist_ok=False);folder=out/'results';folder.mkdir()
xml=out/'model.xml';xml.write_text('<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom type="box" size=".1 .2 .3"/></body></worldbody></mujoco>');model=mujoco.MjModel.from_xml_path(str(xml))
def clip(name,frames,shift):
 selected_xml=xml
 if os.environ.get('UMR_FOLDER_ROBOTS'):
  selected_xml=Path('/home/sunteng/HPXLoco_ht/GMR/assets/unitree_g1/g1_mocap_29dof.xml') if name!='b.npz' else repo/'assets/PiPlusPro/xml/PiPlusPro_S_12L10A2G2H1W_ZedMini.xml'
 selected=mujoco.MjModel.from_xml_path(str(selected_xml));q=np.tile(selected.qpos0,(frames,1));q[:,0]=shift+np.arange(frames)*.1
 fields={}
 if os.environ.get('UMR_FOLDER_OVERLAYS'):
  rng=np.random.default_rng(frames);n=8;dist=rng.uniform(-.01,.08,(frames,n)).astype(np.float32);dist[0]=1.
  fields=dict(source_points=rng.normal(0,.1,(frames,n,3)).astype(np.float32),robot_contact_geom_ids=np.full(n,selected.ngeom-1,np.int32),robot_contact_local_pos=rng.normal(0,.02,(n,3)).astype(np.float32),source_ground_contact_distances=dist)
 np.savez(folder/name,qpos=q,robot_xml=str(selected_xml),fps=np.array(24.+shift),**fields)
if not os.environ.get('UMR_FOLDER_START_EMPTY'):clip('a.npz',7,0);clip('b.npz',11,2)
def decode(data):
 n,c=struct.unpack('<QQ',data[:16]);v=msgspec.msgpack.decode(zstandard.ZstdDecompressor().decompress(data[16:16+c]));buffers=[];offset=16+c
 for size in v['binaryBufferLengths']:
  offset+=(-offset)%8;buffers.append(data[offset:offset+size]);offset+=size
 def visit(x):
  if isinstance(x,dict):
   if '__binary_index' in x:return dict(dtype=x['dtype'],bytes=buffers[x['__binary_index']].hex())
   return {k:visit(v) for k,v in x.items()}
  if isinstance(x,list):return [visit(v) for v in x]
  return x
 return visit(v['messages'])
def drain(ws,timeout=.2):
 result=[]
 while True:
  try:result+=decode(ws.recv(timeout=timeout))
  except TimeoutError:return result
camera=dict(type='ViewerCameraMessage',wxyz=[1.,0.,0.,0.],position=[3.,4.,5.],fov=1.2,near=.01,far=1000.,image_height=600,image_width=800,look_at=[0.,0.,1.],up_direction=[0.,0.,1.])
processes=[];sockets=[];labels=[];reports=[]
def socket(i):return connect(f'ws://127.0.0.1:{(processes[i][1]/"port").read_text()}',subprotocols=['viser-v1.1.1'],compression=None,max_size=64*1024*1024)
def replay(ws):
 result=[];deadline=time.monotonic()+90
 while not any(m['type']=='ReplayDoneMessage' for m in result):
  assert time.monotonic()<deadline,'replay did not complete'
  result+=decode(ws.recv(timeout=30))
 return result+drain(ws,.15)
def canonical(messages):
 mapping={m['uuid']:f'GUI{m["props"]["order"]}' for m in messages if m['type'].startswith('Gui') and 'props' in m and 'order' in m['props']}
 text=json.dumps(messages)
 for uid,name in mapping.items():text=text.replace(uid,name)
 messages=json.loads(text);state={}
 for m in messages:
  kind=m['type'];m=dict(m)
  # A tombstone can survive until every slow client consumes it. The exact GC
  # watermark policy is tested separately; here compare the resulting scene,
  # not whether an otherwise harmless removal is still present in a replay.
  if kind in ('RemoveSceneNodeMessage','GuiRemoveMessage'):continue
  if 'run_id' in m:m['run_id']='RUN'
  if kind=='GuiUpdateMessage':
   for k,v in m['updates'].items():state[kind+':'+m['uuid']+':'+k]=v
  else:state[kind+':'+m.get('name',m.get('uuid',''))]=m
 return state
try:
 for native in (False,True):
  d=out/('native' if native else 'reference');d.mkdir();log=(d/'log').open('w')
  command=[str(binary.resolve()),'view','--root',str(native_root),'--result-dir',str(folder),'--viewer-backend','viser','--paused','--viser-host','127.0.0.1','--viser-port','0','--show-source-slots','--show-robot-slots','--show-ground-contact-map'] if native else [sys.executable,__file__,'--oracle',str(repo),str(folder),str(d/'port'),str(d/'stop')]
  process=subprocess.Popen(command,stdout=log,stderr=log,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','UMR_VISER_TEST_PORT':str(d/'port'),'UMR_VISER_TEST_STOP':str(d/'stop')});processes.append((process,d,log));deadline=time.monotonic()+30
  while not (d/'port').exists():
   assert process.poll() is None,(d,(d/'log').read_text());assert time.monotonic()<deadline;time.sleep(.02)
  ws=socket(int(native));sockets.append(ws);initial=replay(ws);labels.append({m['props']['label']:m['uuid'] for m in initial if m['type'] in ('GuiButtonMessage','GuiSliderMessage','GuiCheckboxMessage','GuiDropdownMessage')});ws.send(msgspec.msgpack.encode(camera));drain(ws)
 def check(stage):
  results=[]
  for i in range(2):
   # Replay from a fresh connection compares persistent scene/GUI state after
   # asynchronous callback completion; it excludes private notifications.
   deadline=time.monotonic()+90
   while True:
    with socket(i) as ws:messages=replay(ws)
    busy=any(m['type']=='GuiButtonMessage' and m['props'].get('label')=='Refresh' and m['props'].get('disabled') for m in messages)
    if not busy:break
    assert time.monotonic()<deadline,'clip remained loading'
   results.append(canonical(messages))
  for label,value in zip(('reference','native'),results):(out/f'{stage}_{label}.json').write_text(json.dumps(value,indent=2))
  assert results[0]==results[1],(stage,[(k,str(results[0].get(k))[:200],str(results[1].get(k))[:200]) for k in results[0].keys()|results[1].keys() if results[0].get(k)!=results[1].get(k)][:20])
  reports.append(dict(stage=stage,persistent_fields=len(results[0]),exact=True))
 def click(label,value=True):
  for i,ws in enumerate(sockets):ws.send(msgspec.msgpack.encode(dict(type='GuiUpdateMessage',uuid=labels[i][label],updates=dict(value=value))))
  for ws in sockets:drain(ws,.5)
 check('initial')
 if os.environ.get('UMR_FOLDER_START_EMPTY'):
  clip('a.npz',7,0);clip('b.npz',11,2);click('Refresh');check('arrived')
 click('Next clip');check('next_clip');click('Next frame (D)');check('next_frame');click('Previous clip');check('previous_clip');click('Result clip','b.npz');check('dropdown')
 click('Fixed camera (F): ON');click('Previous clip');check('preserve_unlocked_camera')
 (folder/'a.npz').unlink();click('Refresh');check('active_removed')
 (folder/'b.npz').unlink();click('Refresh');check('empty')
 clip('new.npz',5,4);click('Refresh');check('new_result')
 np.savez(folder/'z_bad.npz',qpos=np.tile(model.qpos0,(3,1)),robot_xml=str(out/'missing.xml'))
 click('Refresh');check('invalid_listed');click('Result clip','z_bad.npz');check('load_failed');click('Next frame (D)');check('failed_scene_remains_removed')
 clip('recovered.npz',8,1);click('Refresh');click('Result clip','recovered.npz');check('recovered')
 (out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
finally:
 for ws in sockets:ws.close()
 for process,d,log in processes:
  (d/'stop').touch()
  try:process.wait(timeout=15)
  except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=5)
  log.close()
