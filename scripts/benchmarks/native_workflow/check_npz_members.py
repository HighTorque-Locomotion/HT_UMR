"""NPZ member naming and byte payloads versus original source cache loader."""
import io,json,subprocess,sys,zipfile
from pathlib import Path
import numpy as np
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
buffer=io.BytesIO();np.save(buffer,np.arange(6,dtype=np.float32).reshape(2,3))
cases=[ [('points.npy',buffer.getvalue()),('README.txt',b'hello world')], [('points',buffer.getvalue()),('empty',b'')], [('metadata.npy',b'not actually NPY\x00')], [('qpos.npy',buffer.getvalue()),('qpos.npy',buffer.getvalue())] ]
other=io.BytesIO();np.save(other,np.arange(3,dtype=np.int16))
cases.extend([
 [('a.npy',buffer.getvalue()),('a.npy',other.getvalue())],
 [('a.npy',buffer.getvalue()),('a',b'exact filename wins')],
 [('a',other.getvalue()),('a.npy',buffer.getvalue())],
 [('a.npy.npy',other.getvalue()),('a.npy',buffer.getvalue())],
 [('folder/',b''),('folder/a.npy',buffer.getvalue())],
 [('binary',bytes(range(256))),('zeros',b'\x00\x00')],
])
reports=[]
for index,members in enumerate(cases):
 source=out/f'{index}.npz';dest=out/f'{index}_copy.npz'
 with zipfile.ZipFile(source,'w') as z:
  for name,data in members:z.writestr(name,data)
 with np.load(source,allow_pickle=False) as z:expected={k:np.asarray(z[k]) for k in z.files}
 result=subprocess.run([str(binary),'copy-cache',str(source),str(dest)],capture_output=True,text=True)
 assert result.returncode==0,(index,result.stderr,result.stdout)
 with np.load(dest,allow_pickle=False) as z:
  assert z.files==list(expected),(index,z.files,list(expected))
  for key,a in expected.items():
   b=z[key];assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),(index,key,a,b)
 reports.append(dict(case=index,members=[n for n,_ in members],exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
