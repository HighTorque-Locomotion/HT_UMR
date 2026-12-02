"""File-transfer inline bytes must remain MessagePack bin, not ndarray tags."""
import json,sys,subprocess
from pathlib import Path
import msgspec
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);reports=[]
for n in (0,1,255,256,65535,65536,1024*1024):
 for nested in (False,True):
  data=bytes(i%256 for i in range(n));request=out/f'{n}_{nested}.json';request.write_text(json.dumps(dict(bytes=list(data),nested=nested)));dest=out/f'{n}_{nested}.bin';subprocess.run([str(binary.resolve()),'binary',str(request),str(dest)],check=True)
  expected=msgspec.msgpack.encode(dict(type='FileTransferPart',content=data) if nested else data);assert dest.read_bytes()==expected
  reports.append(dict(size=n,nested=nested,encoded_bytes_exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
