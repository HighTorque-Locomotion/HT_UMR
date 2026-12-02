"""Offline oracle: raw model assets, identical ATen inputs, byte-exact outputs."""
import json,sys,subprocess,os
from pathlib import Path
import numpy as np
import torch,smplx
binary,models,directory=map(Path,sys.argv[1:]);directory.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(1)
device=os.environ.get("UMR_TEST_DEVICE","cpu")
reports=[]
rng=np.random.default_rng(671)
for kind in ['smplh','smplx','smpl']:
    if kind=='smplh':
        path=models/'smplh_models'
        with np.load(path/'neutral/model.npz') as f: data=dict(f)
        for k,shape in [('hands_componentsl',(45,45)),('hands_componentsr',(45,45)),('hands_meanl',(45,)),('hands_meanr',(45,))]:data.setdefault(k,np.zeros(shape,np.float32))
        compat=directory/'SMPLH_NEUTRAL.npz';np.savez(compat,**data)
        model=smplx.SMPLH(str(compat),use_pca=False,flat_hand_mean=True,num_betas=10,ext='npz')
    elif kind=='smplx':
        path=models/'smplx_pkl'
        model=smplx.SMPLX(str(path),use_pca=False,flat_hand_mean=True,num_betas=10,ext='pkl')
    else:
        # Offline-only compatibility dependencies; never added to production env.
        import inspect
        sys.path.insert(0,str(models/'oracle_chumpy'))
        inspect.getargspec=inspect.getfullargspec
        for k,v in {'bool':bool,'int':int,'float':float,'complex':complex,'object':object,'str':str,'unicode':str}.items():setattr(np,k,v)
        path=models/'smpl_models'
        model=smplx.SMPL(str(path),num_betas=10)
    model=model.to(device)
    width=72 if kind=='smpl' else 66
    nb=model.num_betas
    for batch in [1,3]:
      for random in [False,True]:
        name=f'{kind}_{batch}_{random}'
        betas=rng.normal(0,.2,(batch,nb)).astype(np.float32) if random else np.zeros((batch,nb),np.float32)
        pose=rng.normal(0,.1,(batch,width)).astype(np.float32) if random else np.zeros((batch,width),np.float32)
        trans=rng.normal(0,.3,(batch,3)).astype(np.float32) if random else np.zeros((batch,3),np.float32)
        inp=directory/f'{name}_input.npz';out=directory/f'{name}_native.npz'
        np.savez(inp,betas=betas,pose=pose,trans=trans)
        with torch.no_grad():ref=model(betas=torch.from_numpy(betas).to(device),global_orient=torch.from_numpy(pose[:,:3]).to(device),body_pose=torch.from_numpy(pose[:,3:]).to(device),transl=torch.from_numpy(trans).to(device))
        subprocess.run([str(binary),str(path),str(inp),str(out),device,kind],check=True)
        with np.load(out) as native:
          for key in ['vertices','joints']:
            a=getattr(ref,key).cpu().numpy();b=native[key]
            assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(name,key,a.shape,b.shape,float(np.max(np.abs(a-b))))
        reports.append(dict(case=name,device=device,exact=True))
        print(json.dumps(reports[-1]),flush=True)

(directory/"report.json").write_text(json.dumps(reports,indent=2))
