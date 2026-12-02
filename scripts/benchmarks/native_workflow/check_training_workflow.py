"""Offline full CLI training oracle; Python is never used by the native process."""
import json, os, shutil, subprocess, sys, tempfile
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch

binary, scripts, report = sys.argv[1:]
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')

def equal(a, b, key):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, key
        assert a.cpu().numpy().tobytes() == b.cpu().numpy().tobytes(), key
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape, key
        assert a.tobytes() == b.tobytes(), key
    elif isinstance(a, dict):
        assert list(a) == list(b), (key, list(a), list(b))
        for k in a: equal(a[k], b[k], f'{key}.{k}')
        if hasattr(a, '_metadata'): equal(a._metadata, b._metadata, key+'._metadata')
    elif isinstance(a, (list, tuple)):
        assert type(a) == type(b) and len(a) == len(b), key
        for i, (x, y) in enumerate(zip(a,b)): equal(x,y,f'{key}[{i}]')
    else:
        assert type(a) == type(b) and (a == b or isinstance(a,float) and np.isnan(a) and np.isnan(b)), (key,a,b)

results=[]
work=Path(report).with_suffix('.work');work.mkdir(parents=True,exist_ok=True)
with nullcontext(str(work)) as tmp:
    root=Path(tmp)
    rng=np.random.default_rng(9061)
    data=root/'data.npz'
    fields=dict(names=np.array(['smplx_neutral','unitree_g1','piplus']),points=rng.normal(size=(3,64,3)).astype(np.float32))
    dynamic=bool(os.environ.get('UMR_DYNAMIC_SURFACE'))
    if dynamic:
        fields['robot_exterior_surface']=np.array(False)
        for i in range(3):
            fields[f'mesh_vertices_{i}']=rng.normal(size=(21,3)).astype(np.float32)
            fields[f'mesh_faces_{i}']=np.array([[j,j+1,j+2] for j in range(19)],np.int32)
            fields[f'sample_face_ids_{i}']=rng.integers(0,19,64,dtype=np.int32)
    surface_asset=os.environ.get('UMR_SURFACE_ASSET')
    if surface_asset:
        original=np.load(surface_asset,allow_pickle=True)
        fields={k:original[k] for k in original.files}
        fields['points']=fields['points'][:,:64].copy()
        for i in range(len(fields['names'])):fields[f'sample_face_ids_{i}']=fields[f'sample_face_ids_{i}'][:64].copy()
        fields['robot_exterior_surface']=np.array(True)
        fields['robot_exterior_method']=np.array('first_hit')
    np.savez(data,**fields)
    production=os.environ.get('UMR_TRAINING_DATA')
    if production: data=Path(production)
    for device in (['cuda'] if production else ['cpu','cuda']):
        for batch,scheduler,norm in ([(2,'cosine','per_sample_height')] if production else [(2,'cosine','per_sample_height'),(1,'none','mean_radius'),(2,'none','none')]):
            out=root/'output'; ref=root/'reference'
            shutil.rmtree(out,ignore_errors=True); shutil.rmtree(ref,ignore_errors=True)
            args=['--data',str(data),'--out-dir',str(out),'--device',device,'--epochs',('500' if production else '3'),'--batch-size',str(batch),'--latent-dim',('1024' if production else '32'),'--hidden-dim',('512' if production else '24'),'--save-every',('250' if production else '2'),'--log-every','1','--seed','71','--lr-scheduler',scheduler,'--normalize',norm,'--dropout-ratio','0.2']
            if dynamic: args += ['--resample-every','1','--edge-graph','geodesic','--resample-surface-oversample-ratio','3','--resample-surface-curvature-weight','0.7']
            if production or surface_asset: args += ['--template-name',str(np.load(data,allow_pickle=True)['names'][0])]
            with (root/'oracle.log').open('w') as log:
                subprocess.run([sys.executable,str(Path(scripts)/'train_correspondence_template_residual_ae.py'),*args],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            shutil.copytree(out,ref); shutil.rmtree(out)
            with (root/'native.log').open('w') as log:
                subprocess.run([binary,'train-correspondence',*args],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            for file in ref.iterdir():
                if file.suffix=='.pt':
                    equal(torch.load(file,weights_only=False,map_location='cpu'),torch.load(out/file.name,weights_only=False,map_location='cpu'),file.name)
                else:
                    a=np.load(file,allow_pickle=True);b=np.load(out/file.name,allow_pickle=True)
                    assert a.files==b.files,(a.files,b.files)
                    for key in a.files:equal(a[key],b[key],file.name+'.'+key)
            results.append(dict(device=device,batch=batch,scheduler=scheduler,normalization=norm,exact=True))
            print(results[-1],flush=True)
Path(report).write_text(json.dumps(results,indent=2)+'\n')
