"""Cold native AdaPT workflow oracle, existing motion and synthetic racket fixture."""
import json,os,sys,subprocess,shutil
from pathlib import Path
import numpy as np,torch,smplx,trimesh
binary,repo,base,directory=sys.argv[1:];sys.path.insert(0,repo+'/scripts')
from humanoid_retarget_config import load_config
p=Path(directory).resolve();p.mkdir(parents=True,exist_ok=False);output=p/'output'
c=json.loads(Path(base).read_text());ac=load_config(Path(repo)/'robot_configs/humanoid_retarget_unitree_g1_racket_example_adapt.json')
c['robot']=ac['robot'];c['robot']['xml']=str(Path(repo)/'assets/g1/g1_27dof_left_racket_adapt.xml')
with np.load(c['motion']['data']) as a:
 raw={k:a[k] for k in a.files};raw['poses']=raw['poses'][:13];raw['trans']=raw['trans'][:13]
np.savez(p/'raw.npz',**raw)
model=smplx.SMPLX(str(Path(c['smplx_model_dir'])/'SMPLX_NEUTRAL.npz'),ext='npz',gender='neutral',use_pca=False,flat_hand_mean=True,batch_size=1)
with torch.no_grad():body=model()
np.savez(p/'body.npz',vertices_world=body.vertices[0].numpy(),joints_world=body.joints[0].numpy(),faces=model.faces.astype(np.int32))
racket=trimesh.creation.box(extents=[.3,.4,.03]);local=np.asarray(racket.vertices,np.float32);world=local+np.array([1.3,.7,.1],np.float32)
np.savez(p/'racket.npz',vertices_world=world,vertices_local_m=local,faces=np.asarray(racket.faces,np.int32),coordinate_up='z')
transforms=np.tile(np.eye(4,dtype=np.float32),(13,1,1));transforms[:,:3,3]=[1.3,.7,.1]
np.savez(p/'track.npz',mesh_world_transforms=transforms,coordinate_up='z',frame_offset=0)
c['adapt']=dict(source_motion_npz=str(p/'raw.npz'),racket_trajectory_npz=str(p/'track.npz'),prepared_motion_npz=str(output/'motion.npz'),prepared_racket_trajectory_npz=str(output/'track.npz'),source_tpose_npz=str(p/'body.npz'),racket_tpose_npz=str(p/'racket.npz'),source_slot_name='smplx_racket_tpose',downsample_stride=1,target_fps=30.,source_output_up='z',correspondence_viewer_out=str(output/'viewer'))
c['motion'].update(data=str(output/'motion.npz'),seq_key='motion')
c['correspondence'].pop('shared_smplx_template',None);c['correspondence']['reuse_across_smplx_betas']=False;c['correspondence']['smpl_name']='smplx_racket_tpose';c['correspondence']['slots']=str(output/'train/correspondence_slots_final.npz')
c['correspondence']['dataset'].update(out=str(output/'dataset.npz'),num_points=256,exterior_surface=False)
c['correspondence']['train'].update(out_dir=str(output/'train'),template_name='smplx_racket_tpose',epochs=3,batch_size=2,device='cuda',save_every=2,log_every=1,extra_args=dict(latent_dim=32,hidden_dim=24))
c['retarget'].update(out=str(output/'result.npz'),stream_chunk_frames=0,decoupled_source_preprocess=False,smplx_device='cpu');c['retarget'].pop('source_feature_cache_root',None)
c['solver'].update(ground_penetration_hard_constraint=False,object_contact_map_cost=2.,trajectory_warm_start_mode='sequential')
c['solver']['body_segment'].update(module='retarget_body_segment_surface_adapt',object_contact_target='composite_racket_slots',composite_racket=dict(enabled=True,source_tpose_npz=str(p/'body.npz'),tpose_npz=str(p/'racket.npz'),trajectory_npz=str(output/'track.npz')))
config=p/'config.json';config.write_text(json.dumps(c));flags=['--config',str(config),'--stage','all','--skip-view']
for label,cmd in [('reference',[sys.executable,str(Path(repo)/'scripts/humanoid_retarget_pipeline_adapt.py')]),('native',[binary,'adapt-pipeline','--root',repo])]:
 with (p/(label+'.log')).open('w') as log:subprocess.run(cmd+flags,stdout=log,stderr=subprocess.STDOUT,check=True)
 if label=='reference':shutil.copytree(output,p/'reference');shutil.rmtree(output)
def equal(a,b,key):
 if isinstance(a,torch.Tensor):assert isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and a.cpu().numpy().tobytes()==b.cpu().numpy().tobytes(),key
 elif isinstance(a,np.ndarray):assert isinstance(b,np.ndarray) and a.dtype==b.dtype and a.shape==b.shape and (np.array_equal(a,b) if a.dtype.hasobject else a.tobytes()==b.tobytes()),key
 elif isinstance(a,dict):
  assert list(a)==list(b),(key,list(a),list(b))
  for k in a:equal(a[k],b[k],key+'.'+str(k))
 elif isinstance(a,(list,tuple)):
  assert type(a)==type(b) and len(a)==len(b),key
  for i,(x,y) in enumerate(zip(a,b)):equal(x,y,key+'.'+str(i))
 else:assert type(a)==type(b) and (a==b or isinstance(a,float) and np.isnan(a) and np.isnan(b)),(key,a,b)
files=[]
for f in (p/'reference').rglob('*'):
 if not f.is_file():continue
 rel=f.relative_to(p/'reference');other=output/rel;assert other.exists(),rel
 if f.suffix=='.npz':
  with np.load(f,allow_pickle=True) as a,np.load(other,allow_pickle=True) as b:
   assert a.files==b.files,(rel,a.files,b.files)
   for k in a.files:equal(a[k],b[k],str(rel)+'.'+k)
 elif f.suffix=='.pt':equal(torch.load(f,weights_only=False,map_location='cpu'),torch.load(other,weights_only=False,map_location='cpu'),str(rel))
 elif f.suffix=='.json':assert json.loads(f.read_text())==json.loads(other.read_text()),rel
 else:assert f.read_bytes()==other.read_bytes(),rel
 files.append(str(rel))
report=dict(exact=True,artifacts=files,frames=13,epochs=3,points=256,fixture='existing body motion, synthetic racket track, original G1 racket robot; correctness only')
(p/'parity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
