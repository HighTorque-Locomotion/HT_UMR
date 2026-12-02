"""Offline SOMA wrap geometry/labels oracle; original trimesh maintains OBJ order."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
binary,scripts,wrap,neutral=sys.argv[1:]
sys.path.insert(0,scripts)
os.environ['UMR_SOMA_SMPLX_ASSETS_PATH']=wrap
os.environ['UMR_SOMA_ASSETS_PATH']=neutral
import retarget_body_segment_surface as r
with tempfile.TemporaryDirectory() as t:
 p=Path(t)
 mid,faces,_,_,errors=r.smplx_soma_mid_vertex_part_ids()
 low=r.soma_mid_to_low_indices()
 subprocess.run([binary,wrap,neutral,scripts,str(p/'out.npz')],check=True)
 with np.load(p/'out.npz') as a:
  for prefix,file in [('base','base_body.obj'),('wrap','SOMA_wrap.obj')]:
   v,f=r._load_obj_vertices_faces(str(Path(wrap)/'SMPLX'/file))
   for key,x in [(prefix+'_vertices',v),(prefix+'_faces',f)]:
    assert x.dtype==a[key].dtype and x.shape==a[key].shape and x.tobytes()==a[key].tobytes(),(key,x.shape,a[key].shape)
  for key,x in [('mid',mid),('low',mid[low]),('errors',errors)]:
   assert x.dtype==a[key].dtype and x.shape==a[key].shape and x.tobytes()==a[key].tobytes(),key
print(json.dumps(dict(exact=True,arrays=7)))
