"""Dedicated NR CLI cold/reuse oracle, all original runtime metadata retained."""
import json,sys,subprocess,shutil
from pathlib import Path
binary,repo,base,directory=map(Path,sys.argv[1:]);p=directory.resolve();p.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import humanoid_retarget_pipeline_nr as ref
c=json.loads(base.read_text());c['correspondence'].pop('slots',None);c['correspondence']['cache_tag']=p.name
c['correspondence']['dataset'].update(num_points=128,exterior_surface=False,smpl_models=[])
c['correspondence']['train'].update(epochs=3,batch_size=2,device='cuda',save_every=2,log_every=1,extra_args=dict(latent_dim=32,hidden_dim=24))
c['motion']['max_frames']=13
config=p/'config.json';config.write_text(json.dumps(c));flags=['--config',str(config),'--defaults',str(repo/'humanoid_retarget_defaults_nr.json'),'--out',str(p/'result.npz'),'--stage','all','--skip-view']
saved=sys.argv;sys.argv=['nr']+flags
try:args=ref.parse_args()
finally:sys.argv=saved
cfg=ref.load_nr_config(args.config,args.defaults);root,key,seq=ref.resolve_nr_sequence(cfg,args.data,args.seq_key);runtime,_=ref.make_runtime_config(cfg,root,key,seq,p/'inspect',args)
dataset=ref.dataset_out(runtime);slots=ref.slots_out(runtime);train=slots.parent
assert not dataset.exists() and not train.exists(),(dataset,train)
for label,cmd in [('reference',[sys.executable,str(repo/'scripts/humanoid_retarget_pipeline_nr.py')]),('native',[str(binary),'nr-pipeline','--root',str(repo)])]:
 with (p/(label+'.log')).open('w') as log:subprocess.run(cmd+flags,stdout=log,stderr=subprocess.STDOUT,check=True)
 target=p/label;target.mkdir();shutil.copy2(dataset,target/'dataset.npz');shutil.copytree(train,target/'train');shutil.copy2(p/'result.npz',target/'result.npz')
 if label=='reference':dataset.unlink();shutil.rmtree(train);(p/'result.npz').unlink()
subprocess.run([sys.executable,str(Path(__file__).with_name('check_artifact_tree.py')),str(p/'reference'),str(p/'native')],check=True)
# The NR wrapper intentionally repatches metadata even when retargeting is reused.
for label,cmd in [('reference',[sys.executable,str(repo/'scripts/humanoid_retarget_pipeline_nr.py')]),('native',[str(binary),'nr-pipeline','--root',str(repo)])]:
 stamp=slots.stat().st_mtime_ns
 with (p/(label+'_reuse.log')).open('w') as log:subprocess.run(cmd+flags,stdout=log,stderr=subprocess.STDOUT,check=True)
 assert slots.stat().st_mtime_ns==stamp
 assert 'reuse retarget result' in (p/(label+'_reuse.log')).read_text()
print(json.dumps(dict(exact=True,cold=True,reuse=True,dataset=str(dataset),train=str(train))),flush=True)
