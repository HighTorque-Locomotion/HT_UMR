"""Cold topology correspondence and CPU/CUDA deformation parity against SOMA-X."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np,torch,trimesh
from soma.geometry.barycentric_interp import BarycentricInterpolator
binary,assets=sys.argv[1:];torch.set_num_threads(1);rng=np.random.default_rng(134)
w=Path(assets)
source=trimesh.load(w/'MHR/base_body_lod6.obj',maintain_order=True,process=False)
target=trimesh.load(w/'MHR/SOMA_wrap_lod1.obj',maintain_order=True,process=False)
with np.load(w/'SOMA_neutral.npz') as a:ids=a['lod_mid_to_low']
v=source.vertices.astype(np.float32);f=source.faces.astype(np.int64);dst=target.vertices.astype(np.float32)[ids]
with tempfile.TemporaryDirectory() as t:
 p=Path(t);count=0
 for device in ['cpu','cuda:0']:
  ref=BarycentricInterpolator(torch.from_numpy(v).to(device),torch.from_numpy(f).to(device),torch.from_numpy(dst).to(device))
  for batch in [1,3]:
   deformed=np.repeat(v[None],batch,0)+rng.normal(size=(batch,len(v),3)).astype(np.float32)*.3
   np.savez(p/'input.npz',vertices=v,faces=f,target=dst,deformed=deformed)
   with torch.no_grad():expected=ref(torch.from_numpy(deformed).to(device)).cpu().numpy()
   subprocess.run([binary,device,str(p/'input.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as a:
    fields=dict(face_ids=ref.face_ids.cpu().numpy(),bary=ref.bary_coords.cpu().numpy(),tet_faces=ref.F_src_tet.cpu().numpy(),vertices=expected)
    for k,x in fields.items():assert x.shape==a[k].shape and x.dtype==a[k].dtype and x.tobytes()==a[k].tobytes(),(device,batch,k,np.max(abs(x-a[k])),np.count_nonzero(x!=a[k]))
   count+=1
print(json.dumps(dict(exact=True,cases=count,vertices=len(dst))))
