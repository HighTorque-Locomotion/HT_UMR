"""Native delivery integration: reconnect replay and coalesced animation bursts."""
import json,sys,time,subprocess,struct
from pathlib import Path
import msgspec,zstandard
from websockets.sync.client import connect
binary,out=map(Path,sys.argv[1:]);out=out.resolve();out.mkdir(parents=True,exist_ok=False)
log=(out/'log').open('w');process=subprocess.Popen([str(binary.resolve()),str(out),str(out/'port'),str(out/'stop')],stdout=log,stderr=log)
def receive(ws):
 data=ws.recv(timeout=5);n,c=struct.unpack('<QQ',data[:16]);raw=zstandard.ZstdDecompressor().decompress(data[16:16+c]);assert len(raw)==n;return msgspec.msgpack.decode(raw)['messages']
reports=[]
try:
 deadline=time.monotonic()+15
 while not (out/'port').exists():
  assert process.poll() is None
  assert time.monotonic()<deadline
  time.sleep(.01)
 port=int((out/'port').read_text())
 for case in range(8):
  with connect(f'ws://127.0.0.1:{port}',subprotocols=['viser-v1.1.1'],compression=None,max_size=16*1024*1024) as ws:
   messages=[]
   while not any(m.get('name')=='/live' for m in messages):messages+=receive(ws)
   marker=next(i for i,m in enumerate(messages) if m['type']=='ReplayDoneMessage');live=next(i for i,m in enumerate(messages) if m.get('name')=='/live');assert marker<live
   history=[m for m in messages[:marker] if m.get('name','').startswith('/history/')];assert len(history)==400
   assert [m['position'][0] for m in history]==list(range(400))
   ws.send(msgspec.msgpack.encode(dict(type='Flood')));time.sleep(.05)
   updates=[]
   while not (any(m.get('name')=='/animated' for m in updates) and any(m['type']=='SetCameraPositionMessage' for m in updates)):updates+=receive(ws)
   animation=[m for m in updates if m.get('name')=='/animated'];assert len(animation)==1 and animation[0]['position'][0]==9999
   reports.append(dict(case=case,history_messages=400,replay_before_live=True,burst_updates=10000,delivered_animation_updates=1,private_reply=True))
 (out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
finally:
 (out/'stop').touch();process.wait(timeout=10);log.close()
assert process.returncode==0
