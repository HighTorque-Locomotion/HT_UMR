"""Raw MHR TorchScript model parity; assets loaded directly in both runtimes."""
import json,subprocess,sys,tempfile,os
from pathlib import Path
import numpy as np,torch
binary,asset=sys.argv[1:3]
diagnostic=len(sys.argv)>3 and sys.argv[3]=="--diagnostic-deterministic"
if diagnostic:
 torch.use_deterministic_algorithms(True)
 os.environ["UMR_MHR_DIAGNOSTIC_DETERMINISTIC"]="1"
torch.set_num_threads(1)
rng=np.random.default_rng(492)
cases=0
with tempfile.TemporaryDirectory() as t:
 p=Path(t)
 for device in ['cpu','cuda:0']:
  m=torch.jit.load(asset,map_location=device)
  for batch in [1,3]:
   identity=rng.normal(size=(batch,45)).astype(np.float32)*.1
   scale=rng.normal(size=(batch,68)).astype(np.float32)*.02
   flex=rng.normal(size=(batch,6)).astype(np.float32)*.03
   np.savez(p/'in.npz',identity=identity,scale=scale,flex=flex)
   pose=torch.zeros(batch,136).to(device);pose[:,130:136]=torch.from_numpy(flex).to(device)
   with torch.no_grad():out=m(torch.from_numpy(identity).to(device),torch.cat([pose,torch.from_numpy(scale).to(device)],dim=1),torch.zeros(batch,72).to(device))
   subprocess.run([binary,asset,device,str(p/'in.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    for i,x in enumerate(out):
     x=x.detach().cpu().numpy();y=actual[str(i)];assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(device,batch,i,np.max(abs(x-y)))
   cases+=1
print(json.dumps(dict(exact=True,cases=cases,diagnostic_deterministic=diagnostic)))
