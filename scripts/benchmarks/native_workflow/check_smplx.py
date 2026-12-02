import sys,tempfile,subprocess,json,pickle
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,sys.argv[2])
from smplx_model_loader import build_smplx_model
torch.set_num_threads(1);rng=np.random.default_rng(967);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 asset=Path(sys.argv[3])
 if len(sys.argv)>4 and sys.argv[4]=='pkl':
  with np.load(asset/'SMPLX_NEUTRAL.npz',allow_pickle=True) as arrays: data=dict(arrays)
  asset=p/'SMPLX_NEUTRAL.pkl';asset.write_bytes(pickle.dumps(data,protocol=4));del data
 if len(sys.argv)>4 and sys.argv[4]=='overlay':
  base=build_smplx_model(asset,'neutral',1)
  template=base.v_template.detach().numpy()*np.float32(1.1)
  (p/'template.obj').write_text(''.join('v '+' '.join(format(float(x),'.17g') for x in row)+'\n' for row in template))
  np.savez(p/'parameters.npz',scale=np.array([1.17],np.float64))
  (p/'umr_smplx_overlay.json').write_text(json.dumps(dict(format='umr_smplx_overlay_v1',base_model_dir=str(asset.resolve()),template_obj='template.obj',parameters_npz='parameters.npz')))
  asset=p
 for device in ['cpu','cuda']:
  for batch in [1,4,32]:
   model=build_smplx_model(asset,'neutral',batch).to(device)
   for zero in [True,False]:
    pose=np.zeros((batch,66),np.float32) if zero else (rng.normal(size=(batch,66))*.2).astype(np.float32);betas=np.zeros((batch,10),np.float32) if zero else (rng.normal(size=(batch,10))*.1).astype(np.float32);trans=(rng.normal(size=(batch,3))*.1).astype(np.float32)
    with torch.no_grad():out=model(betas=torch.from_numpy(betas).to(device),global_orient=torch.from_numpy(pose[:,:3]).to(device),body_pose=torch.from_numpy(pose[:,3:]).to(device),transl=torch.from_numpy(trans).to(device),left_hand_pose=torch.zeros((batch,45),device=device),right_hand_pose=torch.zeros((batch,45),device=device),return_verts=True)
    expected=dict(vertices=out.vertices.cpu().numpy(),joints=out.joints.cpu().numpy());np.savez(p/'in.npz',pose=pose,betas=betas,trans=trans);subprocess.run([sys.argv[1],str(asset),str(p/'in.npz'),str(p/'out.npz'),device],check=True)
    with np.load(p/'out.npz') as actual:
     for key,value in expected.items():assert value.tobytes()==actual[key].tobytes(),(device,batch,zero,key,float(np.max(np.abs(value-actual[key]))),int(np.count_nonzero(value!=actual[key])))
    count+=1;print(json.dumps(dict(device=device,batch=batch,zero=zero,exact=True)),flush=True)
print(json.dumps(dict(exact=True,cases=count)))
