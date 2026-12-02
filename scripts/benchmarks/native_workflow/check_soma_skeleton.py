"""Default SOMA skeleton buffers/rotations; shared positions isolate CUDA mm."""
import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np,torch
from soma.geometry.skeleton_transfer import SkeletonTransfer
binary,bundle,sources,fixture=sys.argv[1:];torch.set_num_threads(1);cases=[]
with np.load(fixture) as f:inputs={k:f[k] for k in f.files}
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp)
 for device in ['cpu','cuda:0']:
  conv=lambda k:torch.from_numpy(inputs[k]).to(device)
  ref=SkeletonTransfer(conv('parents'),conv('bind'),conv('vertices'),conv('weights'),vertex_ids_to_exclude=conv('exclude'))
  ref._precompute_warp_data()
  for batch in [1,3]:
   target=conv('deformed')[:batch];positions=ref.fit_joint_positions(target);transforms=ref.fit_rotations_warp(positions,target)
   expected={k:v.detach().cpu().numpy() for k,v in ref.named_buffers() if k.startswith('_warp_') and isinstance(v,torch.Tensor)}
   expected['transforms']=transforms.detach().cpu().numpy()
   if device=='cpu':expected['positions']=positions.detach().cpu().numpy()
   np.savez(p/'input.npz',**{**inputs,'deformed':inputs['deformed'][:batch],'oracle_positions':positions.detach().cpu().numpy()})
   subprocess.run([binary,bundle,sources,str(p/f'cache_{device}_{batch}'),device,str(p/'input.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    for k,x in expected.items():
     y=actual[k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(device,batch,k,np.max(abs(x-y)),np.count_nonzero(x!=y))
   cases.append(dict(device=device,batch=batch,exact_fields=len(expected),shared_oracle_positions=True))
print(json.dumps(dict(cases=cases)))
