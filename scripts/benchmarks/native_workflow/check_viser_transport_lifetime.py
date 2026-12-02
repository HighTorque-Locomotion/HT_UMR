"""Transport shutdown with idle HTTP peers and destruction inside callbacks."""
import sys,json,time,subprocess,socket,threading
from pathlib import Path
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosed
import msgspec
binary,out=map(Path,sys.argv[1:]);binary=binary.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=False)
reports=[]
for case in range(26):
 p=out/str(case);p.mkdir();mode=['destroy-callback'] if 3<=case<6 else []
 with (p/'log').open('w') as log:
  process=subprocess.Popen([str(binary),str(p),str(p/'port'),str(p/'stop'),*mode],stdout=log,stderr=log)
  deadline=time.monotonic()+10;port=None
  while port is None:
   assert process.poll() is None
   if (p/'port').exists():
    text=(p/'port').read_text()
    if text:port=int(text)
   if time.monotonic()>deadline:raise TimeoutError('startup')
   time.sleep(.01)
  idle=socket.create_connection(('127.0.0.1',port),timeout=5)
  idle.sendall(b'GET / HTTP/1.1\r\nHost: localhost\r\n')
  ws=connect(f'ws://127.0.0.1:{port}',subprotocols=['viser-v1.1.1'],compression=None)
  racing=[];halt=threading.Event()
  def connectors():
   while not halt.is_set():
    try:racing.append(socket.create_connection(('127.0.0.1',port),timeout=.1))
    except OSError:break
  hammer=None
  if case>=6:
   hammer=threading.Thread(target=connectors);hammer.start();time.sleep(.005)
  start=time.monotonic()
  if mode:
   ws.send(msgspec.msgpack.encode(dict(type='EchoMessage',value='destroy')))
   try:ws.recv(timeout=5)
   except ConnectionClosed:pass
  else:(p/'stop').touch()
  process.wait(timeout=5);assert process.returncode==0,(case,process.returncode)
  halt.set()
  if hammer:hammer.join(timeout=2);assert not hammer.is_alive()
  ws.close();idle.close()
  for connection in racing:connection.close()
  reports.append(dict(case=case,destroy_in_callback=bool(mode),idle_http_peer=True,live_websocket_peer=True,clean_exit=True,racing_connections=len(racing),elapsed=time.monotonic()-start))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
