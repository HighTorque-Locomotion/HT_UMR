import pathlib,json,sys,pickle,subprocess,os,shutil,hashlib,time
import numpy as np
r=pathlib.Path('/home/sunteng/HPXLoco_ht/native_full_20261201');ref=pathlib.Path('/home/sunteng/HPXLoco_ht/native_exact_20261201/repo');w=r/'joblib_serialized_sources_build3';w.mkdir(exist_ok=True)
sys.path[:0]=[str(ref/'scripts'),str(ref)]
import smpl_surface_retarget_common as common
report={}
for name,source in [('soma','soma_multiframe'),('nr','nr_retarget13b')]:
 d=w/name;d.mkdir(exist_ok=True);c=json.loads((r/source/'config.json').read_text());collection,fmt=common.load_motion_collection(pathlib.Path(c['motion']['data']));key,seq=common.select_sequence(collection,c['motion'].get('seq_key',''),0)
 p=d/'motions.pkl';p.write_bytes(pickle.dumps({'motion':seq},protocol=4))
 c['motion'].update(data=str(p),seq_key='motion',seq_index=0,start=0,end=-1,stride=1)
 c['retarget'].update(out=str(d/'result.npz'),smplx_device='cpu',decoupled_source_preprocess=False)
 c['view']={'enabled':False};cf=d/'config.json';cf.write_text(json.dumps(c,indent=2));slots=c['correspondence']['slots']
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',UMR_SOMA_DEVICE='cpu',UMR_SOMA_ASSETS_PATH=str(r/'assets/soma_v010_verified'),PATH=str(r/'deps/node-v24.22.3-linux-x64/bin')+':'+os.environ['PATH'])
 entry=report[name]={'available_frames':common.sequence_frame_count(seq),'max_frames':c['motion'].get('max_frames',0),'commands':[]};(w/'report.json').write_text(json.dumps(report,indent=2))
 for kind in ['reference','native']:
  args=['--config',str(cf),'--slots',slots,'--seq-key','motion']
  cmd=([sys.executable,str(ref/'scripts/retarget_smpl_to_humanoid_surface_vector.py'),*args] if kind=='reference' else [str(r/'parallel_build/umr-native'),'retarget','--root',str(ref),*args,'--reference-full-source'])
  t=time.monotonic()
  with (d/(kind+'.log')).open('w') as log:q=subprocess.run(cmd,cwd=ref,env=env,stdout=log,stderr=subprocess.STDOUT)
  entry['commands'].append({'kind':kind,'argv':cmd,'returncode':q.returncode,'seconds':time.monotonic()-t});(w/'report.json').write_text(json.dumps(report,indent=2))
  if q.returncode:break
  shutil.copyfile(d/'result.npz',d/(kind+'.npz'))
 if len(entry['commands'])==2 and not entry['commands'][-1]['returncode']:
  a=np.load(d/'reference.npz',allow_pickle=True);b=np.load(d/'native.npz',allow_pickle=True);entry['fields']={}
  for k in a.files:
   x,y=a[k],b[k];same=x.shape==y.shape and x.dtype==y.dtype and (np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes());v={'exact':bool(same),'shape':list(x.shape),'dtype':x.dtype.str}
   if not same and x.shape==y.shape and x.dtype.kind in 'fi':v['max_abs']=float(np.max(abs(x-y)))
   entry['fields'][k]=v
  entry['exact']=a.files==b.files and all(v['exact'] for v in entry['fields'].values())
 (w/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({name:entry}),flush=True)
