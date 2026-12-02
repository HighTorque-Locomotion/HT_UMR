"""Differential HTTP and websocket transport against Viser 1.1.1 infrastructure."""
import sys,json,time,subprocess,dataclasses,struct,http.client,gzip
from pathlib import Path
from typing import Any
import msgspec,zstandard
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosed
from viser.infra import Message,WebsockServer
binary,out=map(Path,sys.argv[1:]);binary=binary.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=False)
root=out/'client';root.mkdir();(root/'index.html').write_text('<html>中文 viewer</html>');(root/'script.js').write_text('const x = 1;');(root/'folder').mkdir()
@dataclasses.dataclass
class EchoMessage(Message):
 value:Any
 def redundancy_key(self):return "EchoMessage"
server=WebsockServer('127.0.0.1',0,Message,http_server_root=root,verbose=False);clients={}
@server.on_client_connect
def connected(client):clients[client.client_id]=client
def echo(client,message):clients[client].queue_message(message)
server.register_handler(EchoMessage,echo)
server.start()
log=(out/'native.log').open('w');process=subprocess.Popen([str(binary),str(root),str(out/'port'),str(out/'stop')],stdout=log,stderr=log)
try:
 deadline=time.monotonic()+15
 while not (out/'port').exists():
  assert process.poll() is None
  if time.monotonic()>deadline:raise TimeoutError('native server did not bind')
  time.sleep(.01)
 port=int((out/'port').read_text());ports=[server._port,port];reports=[]
 for path in ('/','/index.html?test=1','/script.js','/missing','/folder','/%2e%2e/secret','/folder%5c..%5cindex.html','/./index.html'):
  for zipped in (False,True):
   rows=[]
   for p in ports:
    c=http.client.HTTPConnection('127.0.0.1',p,timeout=5);c.request('GET',path,headers={'Accept-Encoding':'gzip' if zipped else 'identity'});r=c.getresponse();body=r.read();encoding=r.getheader('Content-Encoding');body=gzip.decompress(body) if encoding=='gzip' else body;rows.append((r.status,r.getheader('Content-Type'),encoding,body));c.close()
   assert rows[0]==rows[1],(path,zipped,rows);reports.append(dict(path=path,gzip=zipped,status=rows[0][0],content_exact=True))
 def unpack(data):
  n,c=struct.unpack('<QQ',data[:16]);inner=zstandard.ZstdDecompressor().decompress(data[16:16+c]);assert len(inner)==n;return msgspec.msgpack.decode(inner)
 for value in (None,True,123,dict(frame=3,speed=1.5),list(range(4096))):
  replies=[]
  for p in ports:
   with connect(f'ws://127.0.0.1:{p}',subprotocols=['viser-v1.1.1'],compression=None) as ws:
    message=dict(value=value,type='EchoMessage');ws.send(msgspec.msgpack.encode(message));reply=unpack(ws.recv(timeout=5));replies.append(reply['messages']);assert not reply['binaryBufferLengths']
  assert replies[0]==replies[1],replies
 reports.append(dict(websocket_echo_cases=5,messages_exact=True))
 for protocol in (None,'viser-v0.0.0','viser-v'+'x'*200):
  rows=[]
  for p in ports:
   try:
    with connect(f'ws://127.0.0.1:{p}',subprotocols=None if protocol is None else [protocol],compression=None) as ws:ws.recv(timeout=5)
   except ConnectionClosed as e:rows.append((e.rcvd.code,e.rcvd.reason))
  assert len(rows)==2 and rows[0]==rows[1],rows
 reports.append(dict(protocol_rejection_cases=3,close_code_and_reason_exact=True))
 for payload in ('text-frame',b'\xa1\xff',b'\xc1'):
  rows=[]
  for p in ports:
   try:
    with connect(f'ws://127.0.0.1:{p}',subprotocols=['viser-v1.1.1'],compression=None) as ws:
     ws.send(payload);ws.recv(timeout=5)
   except ConnectionClosed as e:rows.append((e.rcvd.code,e.rcvd.reason))
  assert len(rows)==2 and rows[0]==rows[1],rows
 reports.append(dict(malformed_frame_cases=3,close_code_and_reason_exact=True))
 (out/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
finally:
 (out/'stop').touch();process.wait(timeout=15);server.stop();log.close()
assert process.returncode==0
