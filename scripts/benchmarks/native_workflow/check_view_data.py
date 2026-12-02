"""Offline viewer overlay/camera data oracle; no display or rendering claim."""
import sys,json,subprocess,copy
from types import SimpleNamespace
from pathlib import Path
import numpy as np
binary,repo,directory=map(Path,sys.argv[1:]);directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
saved=sys.argv;sys.argv=[saved[0]];defaults=ref.parse_args();sys.argv=saved
rng=np.random.default_rng(1931);reports=[]
for case in range(24):
 t,n=13,37
 result=dict(qpos=rng.normal(size=(t,36)),source_points=rng.normal(size=(t,n,3)).astype(np.float32),surface_vector_slot_ids=np.array([-1,3,4,4,8,12,35,39],np.int32),robot_contact_geom_ids=np.arange(n,dtype=np.int32),robot_contact_local_pos=rng.normal(size=(n,3)).astype(np.float32),robot_all_contact_geom_ids=np.arange(n+5,dtype=np.int32),robot_all_contact_local_pos=rng.normal(size=(n+5,3)).astype(np.float32),surface_vector_rest_slot_ids=np.array([3,4,8],np.int32),surface_vector_hand_slot_ids=np.array([4,8,35],np.int32),surface_vector_foot_slot_ids=np.array([8,12],np.int32),source_ground_contact_distances=rng.uniform(-.03,.2,(t,n)).astype(np.float32),source_ground_contact_weight_distances=rng.uniform(0,.4,(t,n)).astype(np.float32),ground_contact_map_threshold=np.array(.1,np.float32),ground_contact_map_max_points=np.array(3,np.int64))
 args=copy.copy(defaults);args.show_source_slots=True;args.camera_mode=['root','robot-smpl-midpoint','fixed-robot-smpl-midpoint'][case%3];args.source_slot_offset=[-2.,1.3,.75];args.source_slot_mode='selected' if case%2 else 'all';args.robot_slot_mode=args.source_slot_mode;args.source_slot_stride=case%3;args.robot_slot_stride=case%4;args.source_slot_max=5 if case%3==0 else 0;args.robot_slot_max=7 if case%4==0 else 0
 args.ground_contact_map_threshold=-1. if case%2 else .075;args.ground_contact_map_max_points=[-1,0,3][case%3]
 if case in [3,7]:result['source_ground_contact_weight_distances']=np.zeros((2,3),np.float32)
 if case in [4,8]:result.pop('surface_vector_slot_ids')
 if case in [6,9]:result['source_points']=np.zeros((0,n,3),np.float32)
 if case in [10,11]:result.pop('robot_all_contact_local_pos')
 if case in [13,14]:result.pop('source_ground_contact_distances')
 if case in [15,16]:result.pop('robot_contact_geom_ids')
 if case==17:result['surface_vector_slot_ids']=np.array([-1,100],np.int32)
 if case==18:result['source_ground_contact_distances'][0,0]=np.nan
 if case==19:args.show_source_slots=False;args.show_robot_slots=False;args.show_ground_contact_map=False
 if case==20:args.follow_root=False;args.lock_camera=False
 if case==21:args.camera_smooth=0.
 if case==22:args.camera_smooth=1.5
 frames=np.array([0,7,2,12,3],np.int32)
 expected={};overlays=[ref.prepare_source_slot_overlay(args,result,frames),ref.prepare_robot_slot_overlay(args,result),ref.prepare_ground_contact_overlay(args,result,frames)]
 for prefix,overlay in zip(['source','robot','ground'],overlays):
  if overlay:
   for k,v in overlay.items():expected[prefix+'.'+k]=np.asarray(v)
 expected['camera.lookat']=ref.fixed_camera_lookat(args,result['qpos'],overlays[0]);expected['camera.distance']=np.asarray(ref.fixed_camera_distance(args,result['qpos'],overlays[0],expected['camera.lookat']))
 camera=ref.make_camera(args,expected['camera.lookat'],distance=float(expected['camera.distance']));state={};poses=[]
 for i,q in enumerate(result['qpos']):
  ref.apply_camera_pose(args,camera,SimpleNamespace(qpos=q),overlays[0],i,expected['camera.lookat'],float(expected['camera.distance']),camera_state=state)
  poses.append([*camera.lookat,camera.distance,camera.azimuth,camera.elevation])
 expected['camera.poses']=np.array(poses,np.float64)
 if 'source_ground_contact_distances' in result:expected['ground.colors']=ref.ground_contact_colors(result['source_ground_contact_distances'],.075,1.)
 p=directory/str(case);p.mkdir();np.savez(p/'input.npz',**result);np.save(p/'frames.npy',frames)
 options={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(args).items()};(p/'options.json').write_text(json.dumps(options))
 subprocess.run([str(binary),str(p/'input.npz'),str(p/'options.json'),str(p/'frames.npy'),str(p/'actual.npz')],check=True)
 with np.load(p/'actual.npz') as actual:
  assert list(expected)==actual.files,(case,list(expected),actual.files)
  for k,v in expected.items():assert v.dtype==actual[k].dtype and v.shape==actual[k].shape and v.tobytes()==actual[k].tobytes(),(case,k,v,actual[k])
 reports.append(dict(case=case,fields=len(expected),exact=True));print(json.dumps(reports[-1]),flush=True)
(directory/'report.json').write_text(json.dumps(reports,indent=2))
