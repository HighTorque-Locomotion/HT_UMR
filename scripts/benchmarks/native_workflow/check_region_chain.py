"""Run native capture then native preparation and compare independent references."""
import json,subprocess,sys
from pathlib import Path
import numpy as np
binary,root,config,slots,profile,capture_reference,prepare_reference,work=sys.argv[1:];w=Path(work);w.mkdir(parents=True,exist_ok=False)
subprocess.run([binary,'capture-regions','--root',root,'--config',config,'--slots',slots,'--out='+str(w/'capture')],check=True)
subprocess.run([binary,'prepare-regions','--root',root,'--mapping',str(w/'capture/mapping.npz'),'--mapping-report',str(w/'capture/mapping.json'),'--slots',slots,'--profile',profile,'--out',str(w/'prepared')],check=True)
fields=0
for actual,ref in [(w/'capture',Path(capture_reference)),(w/'prepared',Path(prepare_reference))]:
 for file in ref.glob('*.npz'):
  with np.load(file,allow_pickle=True) as x,np.load(actual/file.name,allow_pickle=True) as y:
   assert x.files==y.files
   for key in x.files:
    a,b=x[key],y[key];assert a.shape==b.shape and a.dtype==b.dtype and (np.array_equal(a,b) if a.dtype.kind=='O' else a.tobytes()==b.tobytes()),(file.name,key);fields+=1
 for file in ref.glob('*.json'):assert json.loads(file.read_text())==json.loads((actual/file.name).read_text()),file.name
result=dict(exact=True,arrays=fields,reports=2,stages=['capture','prepare']);(w/'parity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
