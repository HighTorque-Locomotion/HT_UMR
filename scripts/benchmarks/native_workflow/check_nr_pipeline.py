"""Cold NR raw FBX/BVH -> dataset -> CUDA training -> G1 retarget oracle."""
import json,sys,subprocess,shutil
from pathlib import Path
binary,repo,base,directory=map(Path,sys.argv[1:]);p=directory.resolve();p.mkdir(parents=True,exist_ok=False);out=p/'output'
c=json.loads(base.read_text());c['motion']['max_frames']=13
c['correspondence']['slots']=str(out/'train/correspondence_slots_final.npz')
c['correspondence']['dataset'].update(out=str(out/'dataset.npz'),num_points=128,exterior_surface=False,smpl_center='spine1',smpl_models=[])
c['correspondence']['train'].update(out_dir=str(out/'train'),template_name='nr_fbx',epochs=3,batch_size=2,device='cuda',save_every=2,log_every=1,extra_args=dict(latent_dim=32,hidden_dim=24))
c['retarget']['out']=str(out/'result.npz')
config=p/'config.json';config.write_text(json.dumps(c))
for label,cmd in [('reference',[sys.executable,str(repo/'scripts/humanoid_retarget_pipeline.py')]),('native',[str(binary),'pipeline','--root',str(repo)])]:
 with (p/(label+'.log')).open('w') as log:
  subprocess.run(cmd+['--config',str(config),'--stage','all','--skip-view'],stdout=log,stderr=subprocess.STDOUT,check=True)
 if label=='reference':shutil.copytree(out,p/'reference');shutil.rmtree(out)
subprocess.run([sys.executable,str(Path(__file__).with_name('check_artifact_tree.py')),str(p/'reference'),str(out)],check=True)
