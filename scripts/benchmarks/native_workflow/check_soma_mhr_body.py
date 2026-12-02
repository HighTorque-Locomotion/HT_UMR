"""Full MHR SOMALayer CPU oracle; GPU shared-fit diagnostic is explicitly separate."""
import sys,json,tempfile,subprocess,os,shutil
from pathlib import Path
import numpy as np,torch
from soma.body.soma import SOMALayer
binary,assets,lod,bundle,sources=sys.argv[1:6];devices=['cuda:0'] if '--cuda-only' in sys.argv else (['cpu'] if '--cpu-only' in sys.argv else ['cpu','cuda:0']);torch.set_num_threads(1);rng=np.random.default_rng(112)
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp);cases=[]
 for device in devices:
  model=SOMALayer(data_root=assets,low_lod=lod=='low',device=device,identity_model_type='mhr',mode='torch',correctives_model_path=None)
  for count,pose_count in [(1,3),(3,1)]:
   identity=rng.normal(size=(count,45)).astype(np.float32)*.1;scale=rng.normal(size=(count,68)).astype(np.float32)*.01;flex=rng.normal(size=(count,6)).astype(np.float32)*.01;poses=rng.normal(size=(pose_count,77,3)).astype(np.float32)*.1;translation=rng.normal(size=(pose_count,3)).astype(np.float32)*.01
   inputs=dict(identity=identity,scale=scale,flex=flex,poses=poses,translation=translation);a={k:torch.from_numpy(v).to(device) for k,v in inputs.items()};expected={};captured={}
   original_fit=model.skeleton_transfer.fit
   def capture_fit(rest):
    fitted=original_fit(rest);captured.update(rest=rest.detach().clone(),fitted=fitted.detach().clone());return fitted
   model.skeleton_transfer.fit=capture_fit
   with torch.no_grad():
    model.prepare_identity(a['identity'],a['scale'],kwargs={'bone_length_flexibles':a['flex']})
    expected.update(public_weights=model.public_batched_skinning.skinning_weights,rest_shape=model._cached_rest_shape,cached_bind=model._cached_bind_transforms_world,fitted=captured['fitted'])
    for absolute in [False,True]:
     result=model.pose(a['poses'],transl=a['translation'],apply_correctives=False,absolute_pose=absolute)
     for key in ['vertices','joints','transforms']:expected[key+str(int(absolute))]=getattr(result,key)
   model.skeleton_transfer.fit=original_fit
   if device!='cpu':inputs.update(oracle_rest=captured['rest'].cpu().numpy(),oracle_fitted=captured['fitted'].cpu().numpy())
   np.savez(p/'in.npz',**inputs)
   subprocess.run([binary,assets,lod,device,bundle,sources,str(p/'warp_cache'),str(p/'in.npz'),str(p/'out.npz')],check=True)
   if os.environ.get('UMR_ORACLE_DEBUG_DIR'):
    debug=Path(os.environ['UMR_ORACLE_DEBUG_DIR']);debug.mkdir(parents=True,exist_ok=True)
    np.savez(debug/'reference.npz',**{k:v.detach().cpu().numpy() for k,v in expected.items()})
    shutil.copy(p/'in.npz',debug/'input.npz');shutil.copy(p/'out.npz',debug/'native.npz')
   mismatches=[]
   with np.load(p/'out.npz') as actual:
    for key,v in expected.items():
     x=v.detach().cpu().numpy();y=actual[key]
     if x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():mismatches.append((device,count,pose_count,key,float(np.max(abs(x-y))),int(np.count_nonzero(x!=y))))
   assert not mismatches,mismatches
   cases.append(dict(device=device,identities=count,poses=pose_count,shared_fit_diagnostic=device!='cpu',fields=len(expected)))
print(json.dumps(dict(exact=True,lod=lod,cases=cases)))
