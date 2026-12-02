"""Actual BONES-SEED batch build-device override and serial failure checks.

Offline oracle only. Uses real MHR assets and a real shape; motion files are
intentionally unreadable because correspondence-only must not decode them.
"""
import argparse,copy,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for key in ['root','native','config','shape','assets','out']:p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(a.root/'scripts'),str(a.root)]
import humanoid_retarget_pipeline as ref
base=ref._clean_config(ref.load_config(a.config))
reports=[]
for failure in [False,True]:
 d=a.out/('serial_failure' if failure else 'device_override');d.mkdir()
 variant='proportional' if failure else 'uniform'
 folder=d/('motions_'+variant)/'bvh';folder.mkdir(parents=True)
 shapes=d/'shapes'/('soma_proportion_fit_mhr_params' if failure else 'soma_uniform_fit_mhr_params');shapes.mkdir(parents=True)
 (d/'soma_assets').symlink_to(a.assets,target_is_directory=True)
 if failure:
  np.savez(shapes/'A01.npz',deliberately_missing_identity=np.zeros(1))
  shutil.copy2(a.shape,shapes/'A02.npz')
 else:shutil.copy2(a.shape,shapes/'soma_base_fit_mhr_params.npz')
 (folder/('walk__A01.bvh' if failure else 'walk.bvh')).write_text('Not BVH; must not be decoded.\n')
 cfg=copy.deepcopy(base);cfg['extends']=[];cfg['smpl_template'].pop('soma_device',None)
 cfg['motion']['data']=None
 corr=cfg.setdefault('correspondence',{});corr.pop('slots',None)
 corr.setdefault('dataset',{}).update(out=str(d/'payload/dataset.npz'),num_points=256)
 corr.setdefault('train',{}).update(out_dir=str(d/'payload/training'),epochs=2,save_every=1,log_every=1,device='cuda')
 cf=d/'config.json';cf.write_text(json.dumps(cfg,indent=2))
 bf=d/'batch.json';bf.write_text(json.dumps({'batch':{'motion_folder':str(folder),'patterns':['*.bvh'],'output_root':str(d/'output'),'temp_config_root':str(d/'configs'),'correspondence_workers':1,'correspondence_build_device':' cpu ','retarget_gpus':'none'}},indent=2))
 cli=['--config',str(cf),'--batch-config',str(bf),'--correspondence-only','--force-build','--force-train']
 env=dict(os.environ,UMR_SOMA_DEVICE='cuda:99',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 outputs={}
 for label,command in [('reference',[sys.executable,str(a.root/'scripts/humanoid_retarget_pipeline_batch.py')]),('native',[str(a.native),'batch','--root',str(a.root)])]:
  with (d/(label+'.log')).open('w') as log:r=subprocess.run(command+cli,env=env,cwd=a.root,stdout=log,stderr=subprocess.STDOUT)
  text=(d/(label+'.log')).read_text()
  if failure:
   assert r.returncode!=0,(label,'invalid shape unexpectedly succeeded')
   if label=='reference':assert '[corr] start template=soma_A02' not in text
   else:
    started=list((d/'configs').rglob('template_*.log'))
    assert len(started)==1 and started[0].name=='template_0.log',started
    assert not list((d/'configs').rglob('template_1.json'))
  else:
   assert r.returncode==0,(label,r.returncode)
   fields={}
   for f in sorted((d/'payload').rglob('*.npz')):
    with np.load(f,allow_pickle=True) as z:fields[str(f.relative_to(d/'payload'))]={k:z[k] for k in z.files}
   assert 'dataset.npz' in fields and 'training/correspondence_slots_final.npz' in fields,fields.keys()
   outputs[label]=fields
  if (d/'payload').exists():shutil.move(str(d/'payload'),str(d/(label+'_payload')))
  if (d/'configs').exists():shutil.move(str(d/'configs'),str(d/(label+'_configs')))
 if not failure:
  assert outputs['reference'].keys()==outputs['native'].keys()
  for name,fields in outputs['reference'].items():
   actual=outputs['native'][name];assert list(actual)==list(fields)
   for key,x in fields.items():
    y=actual[key];assert x.shape==y.shape and x.dtype==y.dtype,(name,key,'schema')
    assert np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes(),(name,key,'value')
 reports.append({'case':'serial_failure' if failure else 'build_device_override','passed':True,'scope':'first template fails; second not started' if failure else 'real CPU MHR dataset and two-epoch CUDA correspondence despite invalid parent SOMA device; all NPZ artifacts exact'})
(a.out/'report.json').write_text(json.dumps(reports,indent=2)+'\n')
print(json.dumps(reports))
