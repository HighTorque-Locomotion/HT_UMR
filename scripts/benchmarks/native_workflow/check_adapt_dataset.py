"""AdaPT source/robot composite dataset exact-array oracle."""
import sys,json,subprocess,shutil
from pathlib import Path
import numpy as np,trimesh
sys.path.insert(0,sys.argv[2]+'/scripts')
from build_adapt_correspondence_dataset import build_adapt_correspondence_dataset
binary,repo,directory=sys.argv[1:];p=Path(directory);p.mkdir(parents=True,exist_ok=False)
body=trimesh.creation.box(extents=[.5,1.3,.3]);racket=trimesh.creation.box(extents=[.4,.5,.04]);racket.apply_translation([.8,.9,.1]);joints=np.zeros((55,3),np.float32);joints[3]=[.1,.2,.3]
np.savez(p/'body.npz',vertices_world=np.asarray(body.vertices,np.float32),faces=np.asarray(body.faces,np.int32),joints_world=joints)
np.savez(p/'racket.npz',vertices_world=np.asarray(racket.vertices,np.float32),faces=np.asarray(racket.faces,np.int32))
for name,mesh in [('body',body),('racket',racket)]:mesh.export(p/(name+'.obj'))
xml=p/'robot.xml';xml.write_text('<mujoco><asset><mesh name="body_mesh" file="body.obj"/><mesh name="racket_mesh" file="racket.obj"/></asset><worldbody><body name="root"><freejoint/><geom type="mesh" mesh="body_mesh" group="2"/><geom type="mesh" mesh="racket_mesh" group="2"/></body></worldbody></mujoco>')
for case in range(3):
 out=p/('dataset'+str(case)+'.npz');config=dict(robot=dict(name='robot_racket',xml=str(xml),point_cloud_center='body:root',sample_pose='tpose',tpose_qpos={},to_smpl_frame=True),smpl_template=dict(source='manual',type='smplx',use_betas=False),adapt=dict(source_tpose_npz=str(p/'body.npz'),racket_tpose_npz=str(p/'racket.npz'),source_slot_name='smplx_racket_tpose'),correspondence=dict(dataset=dict(out=str(out),num_points=256,seed=case,surface_oversample_ratio=4,exterior_surface=case!=0,exterior_method='first_hit',surface_curvature_weight=.2 if case==2 else 0.)))
 path=p/('config'+str(case)+'.json');path.write_text(json.dumps(config));build_adapt_correspondence_dataset(config);expected=p/('expected'+str(case)+'.npz');shutil.copy2(out,expected);out.unlink()
 subprocess.run([binary,'build-adapt-correspondence','--root',repo,'--config',str(path)],check=True)
 with np.load(expected,allow_pickle=True) as a,np.load(out,allow_pickle=True) as b:
  assert a.files==b.files,(a.files,b.files)
  for k in a.files:assert a[k].shape==b[k].shape and a[k].dtype==b[k].dtype and (np.array_equal(a[k],b[k]) if a[k].dtype.hasobject else a[k].tobytes()==b[k].tobytes()),(case,k)
 stamp=out.stat().st_mtime_ns;subprocess.run([binary,'build-adapt-correspondence','--root',repo,'--config',str(path)],check=True);assert stamp==out.stat().st_mtime_ns
 print(json.dumps(dict(case=case,exact=True,fields=len(a.files),reuse=True)),flush=True)
