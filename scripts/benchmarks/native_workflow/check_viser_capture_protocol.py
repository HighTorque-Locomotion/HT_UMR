"""Compare complete capture request/download/notification serialized bytes."""
import json,sys,subprocess
from pathlib import Path
import msgspec
from viser import _messages as m
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);reports=[]
for filename in ('image.png','movie.mp4','payload.bin'):
 for n in (0,1,1024*1024-1,1024*1024,1024*1024+1):
  content=bytes(i%256 for i in range(n));parts=[content[i:i+1024*1024] for i in range(0,n,1024*1024)]
  expected=[m.GetRenderRequestMessage('image/png',2160,3840,80,(1.,0.,0.,0.),(1.,2.,3.),1.2,'RENDER'),m.FileTransferStartDownload(True,'DOWNLOAD',filename,'image/png' if filename.endswith('.png') else 'video/mp4' if filename.endswith('.mp4') else 'application/octet-stream',len(parts),n)]
  expected += [m.FileTransferPart(None,'DOWNLOAD',i,p) for i,p in enumerate(parts)]
  expected += [m.NotificationShowMessage('NOTIFY',m.NotificationProps('Snapshot ready','example',False,True,3.,(54,76,96))),m.NotificationShowMessage('ERROR',m.NotificationProps('Snapshot failed','example',False,True,None,(170,64,64)))]
  expected=msgspec.msgpack.encode([x.as_serializable_dict([]) for x in expected]);dest=out/f'{filename}_{n}.bin';subprocess.run([str(binary.resolve()),str(dest),str(n),filename],check=True);assert dest.read_bytes()==expected,(filename,n)
  reports.append(dict(filename=filename,size=n,all_message_bytes_exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
