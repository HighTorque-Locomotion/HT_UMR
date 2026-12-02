"""Reviewed nullable/string boolean template selection, original capture oracle."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
binary,root,config,neutral,work=sys.argv[1:]
p=Path(work);p.mkdir(parents=True,exist_ok=False);base=json.loads(Path(config).read_text())
for name,value,slotname in [('null',None,'soma_A021'),('false','false','soma'),('off','off','soma')]:
    c=json.loads(json.dumps(base));c['smpl_template']['use_betas']=value
    with np.load(c['correspondence']['slots']) as z:data={k:z[k] for k in z.files}
    data['names']=np.array([slotname,str(data['names'][1])]);slots=p/(name+'_slots.npz');np.savez(slots,**data)
    cfg=p/(name+'.json');cfg.write_text(json.dumps(c));dest=p/name;dest.mkdir()
    for kind,prefix in [('reference',[sys.executable,str(Path(root)/'scripts/local_regions/capture.py')]),('native',[binary,'capture-regions','--root',root])]:
        with (dest/(kind+'.log')).open('w') as log:
            subprocess.run(prefix+['--config',str(cfg),'--slots',str(slots),'--out',str(dest/kind)],env=dict(os.environ,UMR_SOMA_ASSETS_PATH=neutral,UMR_SOMA_DEVICE='cpu'),stdout=log,stderr=subprocess.STDOUT,check=True)
    with np.load(dest/'reference/mapping.npz',allow_pickle=True) as x,np.load(dest/'native/mapping.npz',allow_pickle=True) as y:
        assert x.files==y.files
        for k in x.files:
            a,b=x[k],y[k];assert a.dtype==b.dtype and a.shape==b.shape and (np.array_equal(a,b) if a.dtype.hasobject else a.tobytes()==b.tobytes()),(name,k)
    assert json.loads((dest/'reference/mapping.json').read_text())==json.loads((dest/'native/mapping.json').read_text()),name
print(json.dumps(dict(exact=True,cases=3)))
