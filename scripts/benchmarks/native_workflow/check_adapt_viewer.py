"""Offline viewer artifact oracle: binaries, analysis arrays, JSON semantics."""
import sys,json,subprocess,shutil
from pathlib import Path
import numpy as np
binary,repo,fixture,directory=sys.argv[1:];sys.path.insert(0,repo+'/scripts')
from export_adapt_correspondence_viewer import export_adapt_correspondence_viewer
p=Path(directory).resolve();p.mkdir(parents=True,exist_ok=False);fixture=Path(fixture)
for case in range(6):
 source_case=case%3
 c=json.loads((fixture/('config'+str(source_case)+'.json')).read_text());dataset=fixture/('dataset'+str(source_case)+'.npz')
 with np.load(dataset,allow_pickle=True) as a:
  print(a.files,flush=True) if case==0 else None
  points=a['points'];learned=points.copy();learned+=np.random.default_rng(421+case).normal(0,.01,learned.shape).astype(np.float32)
 c['correspondence']['train']=dict(device=None if case==1 else True,epochs='500' if case==1 else 500.9)
 slots=p/('slots'+str(case)+'.npz');np.savez(slots,target_points=points,reconstructed_slots=learned)
 c['correspondence'].setdefault('dataset',{})['out']=str(dataset);c['correspondence']['slots']=str(slots)
 output=p/('viewer'+str(case));c['adapt']['correspondence_viewer_out']=str(output);path=p/('config'+str(case)+'.json');path.write_text(json.dumps(c))
 export_adapt_correspondence_viewer(c,dataset if case<3 else None,slots if case<4 else None);reference=p/('reference'+str(case));shutil.move(output,reference)
 subprocess.run([binary,'adapt-viewer','--root',repo,'--config',str(path)]+(['--dataset',str(dataset)] if case<3 else [])+(['--slots',str(slots)] if case<4 else []),check=True)
 assert sorted(x.name for x in reference.iterdir())==sorted(x.name for x in output.iterdir())
 for f in reference.iterdir():
  other=output/f.name
  if f.suffix=='.npz':
   with np.load(f) as a,np.load(other) as b:
    assert a.files==b.files
    for k in a.files:assert a[k].shape==b[k].shape and a[k].dtype==b[k].dtype and a[k].tobytes()==b[k].tobytes(),(case,k)
  elif f.suffix=='.json':assert json.loads(f.read_text())==json.loads(other.read_text()),(case,f.name,json.loads(f.read_text()),json.loads(other.read_text()))
  else:assert f.read_bytes()==other.read_bytes(),(case,f.name)
 print(json.dumps(dict(case=case,exact=True,artifacts=len(list(output.iterdir())))),flush=True)
