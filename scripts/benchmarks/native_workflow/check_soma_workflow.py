"""SOMA native entrypoint parity using an existing correspondence slot artifact."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
binary,root,base_config,base_slots,bvh,assets,work=sys.argv[1:];w=Path(work);w.mkdir(parents=True,exist_ok=False)
env=dict(os.environ,UMR_SOMA_ASSETS_PATH=assets)
with np.load(base_slots) as z:data={k:z[k] for k in z.files}
data['names']=np.array(['soma',str(data['names'][1])]);data['center_modes']=np.array(['pelvis',str(data['center_modes'][1])]);np.savez(w/'slots.npz',**data)
config=json.loads(Path(base_config).read_text());config['motion']={'data':bvh,'seq_key':Path(bvh).stem,'max_frames':0,'start':0,'end':-1,'stride':1};config['smpl_template']={'type':'soma','source':'motion','name':'auto'};config.setdefault('correspondence',{})['slots']=str(w/'slots.npz');config['correspondence']['smpl_name']='auto';config.setdefault('retarget',{})['out']=str(w/'result.npz');config['view']={'enabled':False};(w/'config.json').write_text(json.dumps(config,indent=2))
common=['--config',str(w/'config.json'),'--slots',str(w/'slots.npz')]
for kind,prefix in [('reference',[sys.executable,str(Path(root)/'scripts/local_regions/capture.py')]),('native',[binary,'capture-regions','--root',root])]:
 with (w/(kind+'.log')).open('w') as log:subprocess.run(prefix+common+['--out',str(w/kind)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
with np.load(w/'reference/mapping.npz',allow_pickle=True) as x,np.load(w/'native/mapping.npz',allow_pickle=True) as y:
 assert x.files==y.files
 for k in x.files:
  a,b=x[k],y[k];assert a.dtype==b.dtype and a.shape==b.shape and (np.array_equal(a,b) if a.dtype.kind=='O' else a.tobytes()==b.tobytes()),(k,a.dtype,b.dtype,a.shape,b.shape,np.max(abs(a-b)) if a.dtype.kind in 'fi' and a.shape==b.shape else None)
assert json.loads((w/'reference/mapping.json').read_text())==json.loads((w/'native/mapping.json').read_text())
result=dict(capture_exact=True,arrays=16);(w/'parity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
