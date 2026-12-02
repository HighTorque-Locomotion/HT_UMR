"""Offline oracle for native AdaPT synchronized body/racket preparation."""
import json,sys,subprocess,shutil
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2]+'/scripts')
from humanoid_retarget_pipeline_adapt import prepare_adapt_inputs
binary,repo,directory=sys.argv[1:];p=Path(directory);p.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(874)
for case in range(10):
 root=p/str(case);root.mkdir();frames=17;stride=(1,2,4,3,2,4,2,2,2,2)[case]
 motion=dict(poses=rng.normal(size=(frames,55,3)),trans=rng.normal(size=(frames,3)))
 if case%2:motion.update(betas=rng.normal(size=10).astype(np.float64),gender=np.array('female'))
 if case==6:motion['gender']=np.array('neutral',dtype=object)
 if case==7:motion['gender']=np.array(3,dtype=np.int16)
 if case==8:motion['gender']=np.array(1.25,dtype=np.float32)
 np.savez(root/'body.npz',**motion)
 racket=dict(mesh_world_transforms=rng.normal(size=(frames,4,4)),coordinate_up=np.array('y'),frame_offset=np.array(stride*2),extra=np.arange(5,dtype=np.int16))
 if case==4:racket['frame_offset']=np.array(-4)
 if case==5:racket['frame_offset']=np.array(3)
 np.savez(root/'racket.npz',**racket)
 config=dict(adapt=dict(source_motion_npz=str(root/'body.npz'),racket_trajectory_npz=str(root/'racket.npz'),prepared_motion_npz=str(root/'prepared_body.npz'),prepared_racket_trajectory_npz=str(root/'prepared_racket.npz'),downsample_stride=stride,target_fps=29.97,source_output_up='z'))
 if case==9:config['adapt']['source_output_up']=None
 (root/'config.json').write_text(json.dumps(config))
 args=[binary,'adapt-prepare','--root',repo,'--config',str(root/'config.json')]
 if case==5:
  try:prepare_adapt_inputs(config)
  except ValueError:pass
  else:raise AssertionError('reference accepted nondivisible offset')
  r=subprocess.run(args,capture_output=True);assert r.returncode!=0
  assert not (root/'prepared_body.npz').exists();print(json.dumps(dict(case=case,rejected=True)));continue
 a,b=prepare_adapt_inputs(config);shutil.copy2(a,root/'expected_body.npz');shutil.copy2(b,root/'expected_racket.npz');a.unlink();b.unlink()
 subprocess.run(args,check=True)
 for name in ('body','racket'):
  with np.load(root/('expected_'+name+'.npz'),allow_pickle=True) as expected,np.load(root/('prepared_'+name+'.npz'),allow_pickle=True) as actual:
   assert expected.files==actual.files
   for key in expected.files:assert expected[key].dtype==actual[key].dtype and expected[key].shape==actual[key].shape and expected[key].tobytes()==actual[key].tobytes(),(case,name,key)
 times=(a.stat().st_mtime_ns,b.stat().st_mtime_ns);subprocess.run(args,check=True);assert times==(a.stat().st_mtime_ns,b.stat().st_mtime_ns)
 a.unlink();b.unlink();subprocess.run(args+['--dry-run'],check=True);assert not a.exists() and not b.exists()
 print(json.dumps(dict(case=case,exact=True,reuse=True,dry_run=True)),flush=True)
