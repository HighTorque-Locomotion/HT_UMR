import pathlib,json,sys,pickle,subprocess,os,shutil,hashlib,time
import numpy as np
r=pathlib.Path('/home/sunteng/HPXLoco_ht/native_full_20261201');ref=pathlib.Path('/home/sunteng/HPXLoco_ht/native_exact_20261201/repo');w=r/'joblib_collection_full_build2';w.mkdir(exist_ok=True)
sys.path[:0]=[str(ref/'scripts'),str(ref)]
import smpl_surface_retarget_common as common
c=json.loads((r/'lafan_raw_g1/config.json').read_text());collection,fmt=common.load_motion_collection(pathlib.Path(c['motion']['data']));key,seq=common.select_sequence(collection,c['motion'].get('seq_key',''),0)
p=w/'motions.pkl';p.write_bytes(pickle.dumps({'unused':None,42:seq},protocol=4))
c['motion'].update(data=str(p),seq_key='',seq_index=1,max_frames=0,start=0,end=-1,stride=1)
c['retarget'].update(out=str(w/'result.npz'),smplx_device='cpu',decoupled_source_preprocess=False)
c['view']={'enabled':False};cf=w/'config.json';cf.write_text(json.dumps(c,indent=2))
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
report={'frames':common.sequence_frame_count(seq),'binary_sha256':hashlib.sha256((r/'parallel_build/umr-native').read_bytes()).hexdigest(),'commands':[]}
for kind in ['reference','native']:
 cmd=([sys.executable,str(ref/'scripts/retarget_smpl_to_humanoid_surface_vector.py'),'--config',str(cf),'--seq-index','1','--slots','/home/sunteng/HPXLoco_ht/UMR/output/correspondence_unitree_g1_smplx_neutral_betas_c4eb7419e9/correspondence_slots_final.npz'] if kind=='reference' else [str(r/'parallel_build/umr-native'),'retarget','--root',str(ref),'--config',str(cf),'--reference-full-source','--seq-index','1','--slots','/home/sunteng/HPXLoco_ht/UMR/output/correspondence_unitree_g1_smplx_neutral_betas_c4eb7419e9/correspondence_slots_final.npz'])
 t=time.monotonic()
 with (w/(kind+'.log')).open('w') as log:q=subprocess.run(cmd,cwd=ref,env=env,stdout=log,stderr=subprocess.STDOUT)
 report['commands'].append({'kind':kind,'argv':cmd,'returncode':q.returncode,'seconds':time.monotonic()-t});(w/'report.json').write_text(json.dumps(report,indent=2))
 if q.returncode:raise RuntimeError(kind+' failed')
 shutil.copyfile(w/'result.npz',w/(kind+'.npz'))
a=np.load(w/'reference.npz',allow_pickle=True);b=np.load(w/'native.npz',allow_pickle=True)
report['keys_equal']=a.files==b.files;report['fields']={}
for k in a.files:
 x,y=a[k],b[k];same=x.shape==y.shape and x.dtype==y.dtype and (np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes());d={'exact':bool(same),'shape':list(x.shape),'dtype':x.dtype.str}
 if not same and x.shape==y.shape and x.dtype.kind in 'fi':d['max_abs']=float(np.max(abs(x-y)))
 report['fields'][k]=d
report['exact']=report['keys_equal'] and all(x['exact'] for x in report['fields'].values());(w/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
