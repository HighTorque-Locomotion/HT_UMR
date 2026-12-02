import sys, tempfile, subprocess, json
from pathlib import Path
import numpy as np, joblib
sys.path.insert(0,sys.argv[2]+"/scripts")
import humanoid_retarget_pipeline_hsi_hoi as reference
rng=np.random.default_rng(6403)
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 for case in range(6):
  path=root/str(case);path.mkdir()
  values=dict(poses=rng.normal(size=(13,165)),trans=rng.normal(size=(13,3)),betas=rng.normal(size=10),gender=np.array('NEUTRAL'),fps=np.array(60.))
  if case<2:
   if case:values['poses']=values.pop('poses').reshape(1,13,165)
   for k,v in values.items():np.save(path/(k+'.npy'),v)
  elif case<4:
   if case==3:
    values['smpl_pose_axis_angle']=values.pop('poses').reshape(13,55,3)
    values['coordinate_up']=np.array(['Z','Y'])
    values['fps']=np.array([120.,60.])
   np.savez(path/'motion_actor_smplx.npz',**values)
  else:
   recon=path/'recon';recon.mkdir();(path/'object_usd').mkdir()
   path=recon/'actor.pkl';(path.parent.parent/'object_usd'/'actor.usd').touch()
   values.update(gender='NEUTRAL',model='smplx',scale=np.array([1.3]),mocap_frame_rate=60.)
   if case==5:values.pop('betas')
   joblib.dump({'human_data':values},path,compress=3 if case==5 else 0)
  if case==2:
   (path/'椅子.obj').touch();(path/'prop_椅子.csv').touch()
  if case==3:
   (root/'object_meshes').mkdir(exist_ok=True)
   (path/'metadata.json').write_text(json.dumps(dict(dataset='HiPHI',objects=[dict(object_id='椅子😀',mesh_id='chair') ])))
  expected=reference.load_samp_motion(path)
  output=root/f'{case}.npz'
  subprocess.run([sys.argv[1],str(path),str(output)],check=True)
  with np.load(output) as actual:
   for k in ('poses','trans','betas'):
    assert actual[k].shape==expected[k].shape and actual[k].dtype==expected[k].dtype and actual[k].tobytes()==expected[k].tobytes(),(case,k)
  actual=json.loads(Path(str(output)+'.json').read_text())
  for k,v in actual.items():assert v==expected[k],(case,k,v,expected[k])
  print(json.dumps(dict(exact=True,case=case,fields=9)),flush=True)

  exported=reference.export_standard_motion_npz('actor test',path,root/f'export_{case}',False)
  subprocess.run([sys.argv[1],str(path),str(output),'actor test'],check=True)
  with np.load(exported) as reference_npz,np.load(output) as actual_npz:
   assert reference_npz.files==actual_npz.files
   for k in reference_npz.files:
    a,b=reference_npz[k],actual_npz[k]
    assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),(case,k,a,b)
  print(json.dumps(dict(export_exact=True,case=case,fields=17)),flush=True)
