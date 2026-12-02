import sys,json,tempfile,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,sys.argv[2]+'/scripts')
import humanoid_retarget_pipeline_hsi_hoi as reference
root=Path(sys.argv[2]);reference.ROOT=root
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp);seq=p/'HiPHI'/'train'/'actor';seq.mkdir(parents=True)
 for k,v in dict(poses=np.zeros((13,165)),trans=np.zeros((13,3)),betas=np.zeros(10)).items():np.save(seq/(k+'.npy'),v)
 (seq/'metadata.json').write_text(json.dumps(dict(dataset='hiphi',objects=[])))
 defaults=p/'defaults.json';defaults.write_text(json.dumps(dict(robot=dict(name='unitree_g1',point_cloud_center='body:pelvis',xml=str(root/'assets/unitree_g1/g1.xml')),hiphi=dict(non_interaction_overrides=dict(solver=dict(object_contact_cost=0))),solver=dict(trajectory_warm_start_mode='forward'))))
 for case in range(5):
  cfg=dict(motion=dict(data=str(seq.parent.parent),seq_key='actor'),smpl_template=dict(name='custom'),correspondence={})
  if case==1:cfg['correspondence']=dict(reuse_across_smplx_betas=True,slots='slots.npz',smpl_name='shared',shared_smplx_template=dict(name='shared',betas=[0.]*10))
  if case==2:
   cfg['motion']['data']=str(seq);cfg['motion']['seq_key']='a'*200
  if case==3:
   cfg['motion']['data']=str(p);cfg['motion']['seq_key']='alias';(p/'manifest.json').write_text(json.dumps(dict(sequences=[dict(seq_name='alias',data_dir=str(seq))])))
  args=dict(data=None,seq_key=None,start=None,end=None,stride=None,max_frames=None,stream_chunk_frames=None,out=None,dry_run=True)
  if case==4:args.update(data=str(seq),seq_key='测试 actor',start=2,end=11,stride=2,max_frames=3,stream_chunk_frames=7,out=str(p/'result.npz'))
  config=p/'user.json';config.write_text(json.dumps(cfg));opts=p/'args.json';opts.write_text(json.dumps(args));work=p/'work'
  baseline=reference.load_hsi_hoi_config(config,defaults)
  key,path=reference.resolve_samp_sequence(baseline,Path(args['data']) if args['data'] else None,args['seq_key'])
  expected,_=reference.make_runtime_config(baseline,key,path,work/'motion'/(reference.safe_name(key)+'.npz'),work,SimpleNamespace(**args))
  out=p/'native.json';subprocess.run([sys.argv[1],str(config),str(defaults),str(root),str(opts),str(work),str(out)],check=True)
  actual=json.loads(out.read_text());assert actual==expected,(case,actual,expected)
  print(json.dumps(dict(exact=True,case=case)),flush=True)

  if len(sys.argv)>3:
   args.update(config=config,defaults=defaults,stage='prepare',force_build=False,force_train=False,force_retarget=False,skip_view=True,dry_run=False)
   reference.run_pipeline(SimpleNamespace(**args),work)
   config_file=work/'configs'/(reference.safe_name(key)+'_runtime_config.json')
   motion_file=work/'motion'/(reference.safe_name(key)+'.npz')
   expected_config=json.loads(config_file.read_text())
   with np.load(motion_file) as data:expected_arrays={k:data[k] for k in data.files}
   cli=[sys.argv[3],'hsi-pipeline','--root',str(root),'--config',str(config),'--defaults',str(defaults),'--stage','prepare','--work-dir',str(work)]
   for k in ('data','seq_key','start','end','stride','max_frames','stream_chunk_frames','out'):
    if args[k] is not None:cli.extend(['--'+k.replace('_','-'),str(args[k])])
   subprocess.run(cli,check=True)
   assert json.loads(config_file.read_text())==expected_config
   with np.load(motion_file) as data:
    assert data.files==list(expected_arrays)
    for k,v in expected_arrays.items():assert data[k].dtype==v.dtype and data[k].shape==v.shape and data[k].tobytes()==v.tobytes(),(case,k)
   print(json.dumps(dict(prepare_exact=True,case=case)),flush=True)
