"""Cold native Warp compiler + kernel parity, including degenerate vectors."""
import json,sys,subprocess,tempfile
from pathlib import Path
import numpy as np,torch,warp as wp
from soma.geometry.align_vectors_warp import align_vectors_warp, _compute_covariance_fp32,_compute_auto_fp32,_compute_rodrigues_fp32
binary,bundle,sources=sys.argv[1:];torch.set_num_threads(1);wp.init();rng=np.random.default_rng(887)
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);cases=0
 for device in ['cpu','cuda:0']:
  counts=np.array([0,2,3,5,7,13,100],np.int32);offsets=np.r_[0,np.cumsum(counts)[:-1]].astype(np.int32)
  a=rng.normal(size=(sum(counts),3)).astype(np.float32);b=rng.normal(size=a.shape).astype(np.float32)
  a[:2]=0;b[:2]=0
  sa=rng.normal(size=(21,3)).astype(np.float32);sb=rng.normal(size=sa.shape).astype(np.float32);sa[:3]=np.eye(3);sb[:3]=-sa[:3]
  np.savez(p/'input.npz',target=a,source=b,offsets=offsets,counts=counts,single_target=sa,single_source=sb)
  conv=lambda x,d:wp.from_torch(torch.from_numpy(x).to(device).contiguous(),dtype=d)
  cov=wp.zeros(len(counts),dtype=wp.mat33,device=device);rot=wp.zeros(len(counts),dtype=wp.mat33,device=device);rod=wp.zeros(len(sa),dtype=wp.mat33,device=device)
  wp.launch(_compute_covariance_fp32,dim=len(counts),inputs=[conv(a,wp.vec3),conv(b,wp.vec3),conv(offsets,wp.int32),conv(counts,wp.int32),cov],device=device)
  wp.launch(_compute_auto_fp32,dim=len(counts),inputs=[cov,rot],device=device)
  wp.launch(_compute_rodrigues_fp32,dim=len(sa),inputs=[conv(sa,wp.vec3),conv(sb,wp.vec3),rod],device=device)
  expected={k:v.numpy() for k,v in [('covariance',cov),('rotation',rot),('rodrigues',rod)]}
  expected['aligned']=align_vectors_warp(torch.from_numpy(a).to(device),torch.from_numpy(b).to(device),torch.from_numpy(offsets).to(device),torch.from_numpy(counts).to(device)).detach().cpu().numpy()
  command=[binary,bundle,sources,str(p/device.replace(':','_')),device,str(p/'input.npz'),str(p/'output.npz')]
  subprocess.run(command,check=True)
  cache=p/device.replace(':','_');before={f.name:(f.stat().st_size,f.stat().st_mtime_ns) for f in cache.iterdir()}
  for _ in range(2):subprocess.run(command,check=True)
  after={f.name:(f.stat().st_size,f.stat().st_mtime_ns) for f in cache.iterdir()}
  assert before==after,('cache not reused',device,before,after)
  with np.load(p/'output.npz') as actual:
   for k,x in expected.items():
    y=actual[k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(device,k,np.max(abs(x-y)),np.count_nonzero(x!=y))
  cases+=1
 print(json.dumps(dict(exact=True,cases=cases,warm_reuses_per_device=2)))
