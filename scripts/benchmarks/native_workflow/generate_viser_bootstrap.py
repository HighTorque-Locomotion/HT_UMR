"""Offline capture of Viser server bootstrap messages, not runtime conversion."""
import sys,json,viser
from pathlib import Path
from viser.infra import WebsockServer
captured=[];original=WebsockServer.queue_message
WebsockServer.queue_message=lambda self,message:(captured.append(message),original(self,message))[-1]
server=viser.ViserServer(host='127.0.0.1',port=0,label='UMR Retarget Viewer')
try:
 buffers=[];messages=[m.as_serializable_dict(buffers) for m in captured]
 Path(sys.argv[1]).write_text(json.dumps(dict(version=viser.__version__,messages=messages,buffers=[bytes(b).hex() for b in buffers]),indent=2))
finally:server.stop();WebsockServer.queue_message=original
