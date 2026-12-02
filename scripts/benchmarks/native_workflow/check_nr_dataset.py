"""Raw NR cold correspondence dataset oracle, no preconverted production input."""
import json,sys,subprocess,shutil
from pathlib import Path
import numpy as np
binary,repo,directory=map(Path,sys.argv[1:]);directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'))
import humanoid_retarget_pipeline as ref
xml=directory/'robot.xml';xml.write_text('<mujoco><worldbody><body name="root"><freejoint/><geom type="box" size=".2 .3 .4" group="2"/></body></worldbody></mujoco>')
for i,center in enumerate(['spine1','bbox_ratio','model_origin','hips']):
 output=directory/f'dataset{i}.npz'
 config=dict(robot=dict(name='test_robot',xml=str(xml),point_cloud_center='body:root',sample_pose='raw',to_smpl_frame=True),motion=dict(data=str(repo/'sample_data/nr/xuzeyan_seat09'),seq_key='',seq_index=0),smpl_template=dict(type='nr_fbx',name='nr_fbx',source='motion'),correspondence=dict(dataset=dict(out=str(output),num_points=64,seed=i,surface_oversample_ratio=2,surface_curvature_weight=.1 if i==1 else 0.,exterior_surface=False,smpl_center=center)))
 path=directory/f'config{i}.json';path.write_text(json.dumps(config))
 ref.build_correspondence_dataset(config,force=True)
 expected=directory/f'expected{i}.npz';shutil.copy2(output,expected);output.unlink()
 subprocess.run([str(binary),'build-correspondence','--root',str(repo),'--config',str(path),'--out',str(output)],check=True)
 with np.load(expected,allow_pickle=True) as a,np.load(output,allow_pickle=True) as b:
  assert a.files==b.files,(a.files,b.files)
  for k in a.files:
   assert a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and (np.array_equal(a[k],b[k]) if a[k].dtype.hasobject else a[k].tobytes()==b[k].tobytes()),k
 print(json.dumps(dict(case=center,fields=len(a.files),exact=True)),flush=True)
