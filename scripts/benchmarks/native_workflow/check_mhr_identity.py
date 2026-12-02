"""MHR identity, topology transfer and hole blending component oracle."""
import json,subprocess,sys,tempfile,os
from pathlib import Path
import numpy as np,torch
from soma.body.identity_model import MHRIdentityModel
binary,assets,lod=sys.argv[1:4];diagnostic='--diagnostic-deterministic' in sys.argv
if diagnostic:torch.use_deterministic_algorithms(True);os.environ['UMR_MHR_DIAGNOSTIC_DETERMINISTIC']='1'
torch.set_num_threads(1);rng=np.random.default_rng(936);w=Path(assets)
with np.load(w/'SOMA_neutral.npz') as a:ids=a['lod_mid_to_low'];faces=a['triangles_low'];exclude=np.concatenate([a['segment_eye_bags'],a['segment_mouth_bag']]);mid_count=a['mean'].shape[0]
if lod=='low':
 inv=np.full(mid_count,-1,np.int64);inv[ids]=np.arange(len(ids));exclude=inv[exclude];exclude=exclude[exclude>=0]
with tempfile.TemporaryDirectory() as t:
 p=Path(t);cases=0
 for device in ['cpu','cuda:0']:
  kw=dict(vertex_ids_to_exclude=torch.from_numpy(exclude).to(device))
  if lod=='low':kw.update(nv_lod_mid_to_low=torch.from_numpy(ids).long().to(device),soma_low_lod_faces=torch.from_numpy(faces).to(device))
  model=MHRIdentityModel(w,lod=='low',device,**kw)
  for batch in [1,3]:
   identity=rng.normal(size=(batch,45)).astype(np.float32)*.1;scale=rng.normal(size=(batch,68)).astype(np.float32)*.02;flex=rng.normal(size=(batch,6)).astype(np.float32)*.03
   with torch.no_grad():ref=model(torch.from_numpy(identity).to(device),torch.from_numpy(scale).to(device),kwargs={'bone_length_flexibles':torch.from_numpy(flex).to(device)}).cpu().numpy()
   np.savez(p/'in.npz',identity=identity,scale=scale,flex=flex)
   subprocess.run([binary,assets,lod,device,str(p/'in.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as a:
    x=a['vertices'];assert x.shape==ref.shape and x.dtype==ref.dtype and x.tobytes()==ref.tobytes(),(device,batch,np.max(abs(x-ref)),np.count_nonzero(x!=ref))
   cases+=1
print(json.dumps(dict(exact=True,lod=lod,cases=cases,diagnostic_deterministic=diagnostic)))
