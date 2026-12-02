"""Endian and embedded-NUL scalar decoding, independently checked with NumPy."""
import json,subprocess,sys
from pathlib import Path
import numpy as np
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
arrays={}
for endian in ['<','>']:
 for i,text in enumerate(['','hello','中🙂','a\0b','\0abc','abc\0']):
  arrays[f'{endian}{i}']=np.asarray(text,dtype=endian+'U9')
arrays['bytes']=np.asarray(b'a\0b',dtype='S9')
np.savez(out/'input.npz',**arrays)
expected={k:(a.item().decode('ascii') if a.dtype.kind=='S' else a.item()) for k,a in arrays.items()}
p=subprocess.run([str(binary),str(out/'input.npz')],capture_output=True,text=True,check=True)
assert json.loads(p.stdout)==expected,(json.loads(p.stdout),expected)
(out/'report.json').write_text(json.dumps({'exact':True,'cases':len(arrays)},indent=2)+'\n')
print(len(arrays),'scalars exact')
