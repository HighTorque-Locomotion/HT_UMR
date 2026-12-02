"""Offline paired AdaPT full/stream G1 numerical oracle; synthetic racket track."""
import json, os, subprocess, sys, shutil
from pathlib import Path
import numpy as np
import trimesh
binary, repo, config, directory = sys.argv[1:]
p = Path(directory).resolve(); p.mkdir(parents=True, exist_ok=False)
c = json.loads(Path(config).read_text())
frames = int(os.environ.get('UMR_ADAPT_TEST_FRAMES', '13'))
with np.load(c['motion']['data']) as a:
    motion = {k:a[k] for k in a.files}
    motion['poses'] = motion['poses'][:frames]
    motion['trans'] = motion['trans'][:frames]
np.savez(p/'motion.npz', **motion)
c['motion'].update(data=str(p/'motion.npz'), seq_key='motion', max_frames=0)
slots_path = '/home/sunteng/HPXLoco_ht/UMR/output/correspondence_unitree_g1_smplx_neutral_betas_c4eb7419e9/correspondence_slots_final.npz'
with np.load(slots_path) as a:
    points = a['reconstructed_slots'][:,::8].copy()
    names = a['names']; centers = a['center_modes']
racket = trimesh.creation.box(extents=[.3,.4,.03])
local = np.asarray(racket.vertices, np.float32)
world = local + np.array([1.3,.7,.1],np.float32)
# Preserve body correspondences; append dedicated racket correspondences.
source = np.concatenate([points[0], world])
robot = np.concatenate([points[1], np.repeat(points[1,:1], len(world), axis=0)])
np.savez(p/'slots.npz', names=names, center_modes=centers,
         reconstructed_slots=np.stack([source,robot]), target_points=np.stack([source,robot]))
np.savez(p/'body.npz', joints_world=np.zeros((55,3),np.float32))
np.savez(p/'racket.npz', vertices_world=world, vertices_local_m=local,
         faces=np.asarray(racket.faces,np.int32), coordinate_up=str(motion.get('output_up','z')))
transforms=np.tile(np.eye(4,dtype=np.float32),(frames,1,1))
transforms[:,:3,3]=[1.3,.7,.1]
transforms[:,0,3]+=np.arange(frames,dtype=np.float32)*.001
np.savez(p/'racket_motion.npz', mesh_world_transforms=transforms,coordinate_up=str(motion.get('output_up','z')),frame_offset=0)
c['correspondence']['slots']=str(p/'slots.npz')
c['correspondence'].pop('shared_smplx_template',None)
c['correspondence']['reuse_across_smplx_betas']=False
c['retarget'].update(decoupled_source_preprocess=False,stream_chunk_frames=0,smplx_device='cpu')
c['retarget'].pop('source_feature_cache_root',None)
c['solver']['body_segment'].update(module='retarget_body_segment_surface_adapt',object_contact_target='composite_racket_slots',composite_racket=dict(enabled=True,source_tpose_npz=str(p/'body.npz'),tpose_npz=str(p/'racket.npz'),trajectory_npz=str(p/'racket_motion.npz')))
c['solver'].update(ground_penetration_hard_constraint=False,object_contact_map_cost=2.,trajectory_warm_start_mode='sequential')
for mode in ('full','stream','invalid_override'):
    if mode=='invalid_override':c['solver']['body_segment']['cost_config']={'racket':{'sample_slots':2,'point_cost':99.,'normal_cost':99.}}
    stream=mode=='stream'
    c['retarget']['stream_chunk_frames']=7 if stream else 0
    path=p/(mode+'.json');path.write_text(json.dumps(c))
    script='retarget_smpl_to_humanoid_surface_vector'+('_batch' if stream else '')+'.py'
    for label, command in [('reference',[sys.executable,str(Path(repo)/'scripts'/script)]),('native',[binary,'retarget-batch' if stream else 'retarget','--root',repo])]:
        out=p/(mode+'_result.npz')
        with (p/(mode+'_'+label+'.log')).open('w') as log:
            result=subprocess.run(command+['--config',str(path),'--out',str(out)],stdout=log,stderr=subprocess.STDOUT)
        if mode in ('stream','invalid_override'):
            assert result.returncode != 0
            failure=(p/(mode+'_'+label+'.log')).read_text()
            assert ("Unsupported body-segment module 'retarget_body_segment_surface_adapt'" in failure) if stream else ("KeyError" in failure and "racket" in failure)
            assert not out.exists()
            continue
        result.check_returncode()
        shutil.copy2(out,p/(mode+'_'+label+'.npz'))
    if mode in ('stream','invalid_override'):
        print(json.dumps(dict(mode=mode,original_rejection_preserved=True)),flush=True);continue
    with np.load(p/(mode+'_reference.npz'),allow_pickle=True) as a,np.load(p/(mode+'_native.npz'),allow_pickle=True) as b:
        assert a.files==b.files,(a.files,b.files)
        for k in a.files:
            assert a[k].shape==b[k].shape and a[k].dtype==b[k].dtype and (np.array_equal(a[k],b[k]) if a[k].dtype.hasobject else a[k].tobytes()==b[k].tobytes()),(mode,k)
        print(json.dumps(dict(mode=mode,frames=frames,fields=len(a.files),exact=True)),flush=True)
