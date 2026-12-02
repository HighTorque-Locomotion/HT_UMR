"""Offline cold dataset builder oracle, preserving all mesh and sampling fields."""
import json,subprocess,sys,os
from pathlib import Path
import numpy as np
binary,scripts,config,work=sys.argv[1:]
sys.path.insert(0,scripts)
import humanoid_retarget_pipeline as pipeline
work=Path(work);work.mkdir(parents=True,exist_ok=True)
config=Path(config)
cfg=pipeline.load_config(config)
cfg.setdefault('correspondence',{}).setdefault('dataset',{})['out']=str(work/'oracle.npz')
cfg['correspondence']['dataset']['num_points']=int(os.environ.get('UMR_DATASET_POINTS','256'))
# Explicit output and point count are shared by both; computational options unchanged.
path=work/'config.json';path.write_text(json.dumps(cfg,indent=2))
pipeline.build_correspondence_dataset(cfg,force=True)
subprocess.run([binary,'build-correspondence','--root',str(pipeline.ROOT),'--config',str(path),'--out',str(work/'native.npz')],check=True)
a=np.load(work/'oracle.npz',allow_pickle=True);b=np.load(work/'native.npz',allow_pickle=True)
assert a.files==b.files,(a.files,b.files)
for key in a.files:
    x=a[key];y=b[key]
    assert x.dtype==y.dtype and x.shape==y.shape,(key,x.dtype,y.dtype,x.shape,y.shape)
    assert np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes(),key
report=dict(exact=True,fields=len(a.files),names=a['names'].tolist(),points=a['points'].shape)
(work/'parity.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
