"""SOMA identity hole blending: sparse assembly/factor/solve parity."""
import json,subprocess,sys,tempfile
from pathlib import Path
import torch,numpy as np,trimesh
from soma.geometry.laplacian import LaplacianMesh
binary,assets=sys.argv[1:];torch.set_num_threads(1);rng=np.random.default_rng(623)
mesh=trimesh.load(Path(assets)/'MHR/SOMA_wrap_lod1.obj',maintain_order=True,process=False)
with np.load(Path(assets)/'SOMA_neutral.npz') as a:
 v=mesh.vertices.astype(np.float32)[a['lod_mid_to_low']];f=a['triangles_low'].astype(np.int64)
mask=np.ones(len(v),bool);mask[rng.choice(len(v),45,replace=False)]=False
with tempfile.TemporaryDirectory() as t:
 p=Path(t);cases=0
 for device in ['cpu','cuda:0']:
  ref=LaplacianMesh(torch.from_numpy(v).to(device),torch.from_numpy(f).to(device),torch.from_numpy(mask).to(device))
  for batch in [1,3]:
   x=np.repeat(v[None],batch,0)+rng.normal(size=(batch,len(v),3)).astype(np.float32)*.03
   np.savez(p/'in.npz',vertices=v,faces=f,mask=mask,deformed=x)
   with torch.no_grad():expected=ref.solve(torch.from_numpy(x).to(device)).cpu().numpy()
   subprocess.run([binary,device,str(p/'in.npz'),str(p/'out.npz')],check=True)
   fields=dict(vertices=expected,btilde=ref.btilde.cpu().numpy(),factor=ref._chol_factor.cpu().numpy(),L_FF=ref.L_FF.to_dense().cpu().numpy(),L_FG=ref.L_FG.to_dense().cpu().numpy())
   with np.load(p/'out.npz') as a:
    for k,y in fields.items():assert y.shape==a[k].shape and y.dtype==a[k].dtype and y.tobytes()==a[k].tobytes(),(device,batch,k,np.max(abs(y-a[k])),np.count_nonzero(y!=a[k]))
   cases+=1
print(json.dumps(dict(exact=True,cases=cases,vertices=len(v),unknown=45)))
