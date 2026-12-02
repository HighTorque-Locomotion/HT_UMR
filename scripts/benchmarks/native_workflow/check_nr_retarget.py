"""Offline NR/G1 full-path retarget oracle using existing raw motion."""
import json,sys,subprocess,os,shutil
from pathlib import Path
import numpy as np
binary,repo,base,directory=map(Path,sys.argv[1:]);directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import nr_source
c=json.loads(base.read_text());root=repo/'sample_data/nr/xuzeyan_seat09';sequence=next(iter(nr_source.load_nr_motion_collection(root)[0].values()))
c['motion'].update(data=str(root),seq_key='',seq_index=0,start=0,end=-1,stride=1,max_frames=int(os.environ.get('UMR_NR_TEST_FRAMES','13')))
c['smpl_template']=dict(type='nr_fbx',source='motion',use_betas=False,use_gender=False,name='nr_fbx')
with np.load('/home/sunteng/HPXLoco_ht/native_full_20261201/nr_dataset_green1/expected0.npz',allow_pickle=True) as data:source=data['points'][0]
slotpath=Path('/home/sunteng/HPXLoco_ht/UMR/output/correspondence_unitree_g1_smplx_neutral_betas_c4eb7419e9/correspondence_slots_final.npz')
with np.load(slotpath,allow_pickle=True) as data:
 robot=data['reconstructed_slots'][1,::64][:len(source)];robot_name=str(data['names'][1]);robot_center=str(data['center_modes'][1])
assert len(source)==len(robot)
np.savez(directory/'slots.npz',names=np.array(['nr_fbx',robot_name]),center_modes=np.array(['spine1',robot_center]),reconstructed_slots=np.stack([source,robot]),target_points=np.stack([source,robot]))
c['correspondence'].update(slots=str(directory/'slots.npz'),smpl_name='nr_fbx',reuse_across_smplx_betas=False);c['correspondence'].pop('shared_smplx_template',None)
c['retarget'].update(decoupled_source_preprocess=False,stream_chunk_frames=0,smplx_device='cpu');c['retarget'].pop('source_feature_cache_root',None)
c['solver']['body_segment'].update(module='retarget_body_segment_surface_hoi_hsi',uniform_sample_slots=32)
c['solver'].update(ground_penetration_hard_constraint=False,trajectory_warm_start_mode='sequential')
path=directory/'config.json';path.write_text(json.dumps(c))
for label,command in [('reference',[sys.executable,str(repo/'scripts/retarget_smpl_to_humanoid_surface_vector.py')]),('native',[str(binary),'retarget','--root',str(repo)])]:
 with (directory/(label+'.log')).open('w') as log:
  subprocess.run(command+['--config',str(path),'--out',str(directory/'result.npz')],stdout=log,stderr=subprocess.STDOUT,check=True)
 shutil.copy2(directory/'result.npz',directory/(label+'.npz'))
with np.load(directory/'reference.npz',allow_pickle=True) as a,np.load(directory/'native.npz',allow_pickle=True) as b:
 assert a.files==b.files,(a.files,b.files)
 for k in a.files:
  assert a[k].shape==b[k].shape and a[k].dtype==b[k].dtype and (np.array_equal(a[k],b[k]) if a[k].dtype.hasobject else a[k].tobytes()==b[k].tobytes()),(k,np.max(np.abs(a[k]-b[k])) if a[k].dtype.kind in 'fi' else '')
 print(json.dumps(dict(fields=len(a.files),exact=True)),flush=True)
