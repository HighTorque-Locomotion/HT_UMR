"""Original template dataset builder versus native on unconverted body assets."""
import json,sys,subprocess,shutil,inspect
from pathlib import Path
import numpy as np
binary,repo,models,directory=map(Path,sys.argv[1:]);directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
models=models.resolve();sys.path.insert(0,str(models/'oracle_chumpy'))
inspect.getargspec=inspect.getfullargspec
for k,v in {'bool':bool,'int':int,'float':float,'complex':complex,'object':object,'str':str,'unicode':str}.items():setattr(np,k,v)
sys.path.insert(0,str(repo/'scripts'))
import humanoid_retarget_pipeline as ref
xml=directory/'robot.xml';xml.write_text('<mujoco><worldbody><body name="root"><freejoint/><geom type="box" size=".2 .3 .4" group="2"/></body></worldbody></mujoco>')
reports=[]
for kind in ['smpl','smplh','smplx']:
 for case,center in enumerate(['model_origin','spine1','bbox_ratio','pelvis']):
  name=f'{kind}_{case}';output=directory/(name+'.npz')
  spec=dict(type=kind,dir=str(models/('smplx_pkl' if kind=='smplx' else kind+'_models')),genders=['neutral'])
  if case==3:spec['betas']=[.1,-.2,.3]+[0.]*7
  config=dict(robot=dict(name='test_robot',xml=str(xml),point_cloud_center='body:root',sample_pose='raw',to_smpl_frame=True),smpl_template=dict(type=kind,source='config',use_betas=False,name=kind+'_neutral'),correspondence=dict(dataset=dict(out=str(output),smpl_models=[spec],num_points=64,seed=case,surface_oversample_ratio=2,surface_curvature_weight=.1 if case==2 else 0.,exterior_surface=False,smpl_center=center)))
  path=directory/(name+'.json');path.write_text(json.dumps(config))
  try:
   ref.build_correspondence_dataset(config,force=True)
  except RuntimeError as error:
   proc=subprocess.run([str(binary),'build-correspondence','--root',str(repo),'--config',str(path),'--out',str(output)],capture_output=True,text=True)
   assert proc.returncode!=0 and str(error) in proc.stderr and not output.exists(),(name,str(error),proc.stdout,proc.stderr)
   reports.append(dict(case=name,error=type(error).__name__,message=str(error),exact=True))
   print(json.dumps(reports[-1]),flush=True)
   continue
  expected=directory/(name+'_expected.npz');shutil.copy2(output,expected);output.unlink()
  subprocess.run([str(binary),'build-correspondence','--root',str(repo),'--config',str(path),'--out',str(output)],check=True)
  with np.load(expected,allow_pickle=True) as a,np.load(output,allow_pickle=True) as b:
   assert a.files==b.files,(name,a.files,b.files)
   for k in a.files:
    assert a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and (np.array_equal(a[k],b[k]) if a[k].dtype.hasobject else a[k].tobytes()==b[k].tobytes()),(name,k)
   reports.append(dict(case=name,fields=len(a.files),exact=True,names=a['names'].tolist()))
   print(json.dumps(reports[-1]),flush=True)
(directory/'report.json').write_text(json.dumps(reports,indent=2))
