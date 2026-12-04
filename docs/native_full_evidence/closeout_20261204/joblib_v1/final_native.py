import json,pathlib,hashlib,subprocess,os,time,shutil
import numpy as np
r=pathlib.Path('/home/sunteng/HPXLoco_ht/native_full_20261201');binary=r/'parallel_build/umr-native';ref=pathlib.Path('/home/sunteng/HPXLoco_ht/native_exact_20261201/repo');report={}
for name,d in [('lafan_full',r/'joblib_collection_full_build2'),('soma',r/'joblib_serialized_sources_build3/soma'),('nr',r/'joblib_serialized_sources_build3/nr')]:
 c=json.loads((d/'config.json').read_text());slots=c['correspondence'].get('slots') or '/home/sunteng/HPXLoco_ht/UMR/output/correspondence_unitree_g1_smplx_neutral_betas_c4eb7419e9/correspondence_slots_final.npz'
 cmd=[str(binary),'retarget','--root',str(ref),'--config',str(d/'config.json'),'--reference-full-source','--slots',slots,'--seq-index','1'] if name=='lafan_full' else [str(binary),'retarget','--root',str(ref),'--config',str(d/'config.json'),'--reference-full-source','--slots',slots,'--seq-key','motion']
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',UMR_SOMA_DEVICE='cpu',UMR_SOMA_ASSETS_PATH=str(r/'assets/soma_v010_verified'),PATH=str(r/'deps/node-v24.22.3-linux-x64/bin')+':'+os.environ['PATH'])
 entry=report[name]={'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'reference_npz_sha256':hashlib.sha256((d/'reference.npz').read_bytes()).hexdigest(),'argv':cmd};t=time.monotonic()
 with (d/'native_build4.log').open('w') as log:proc=subprocess.run(cmd,cwd=ref,env=env,stdout=log,stderr=subprocess.STDOUT)
 entry.update(returncode=proc.returncode,seconds=time.monotonic()-t)
 if not proc.returncode:
  shutil.copyfile(d/'result.npz',d/'native_build4.npz');a=np.load(d/'reference.npz',allow_pickle=True);b=np.load(d/'native_build4.npz',allow_pickle=True);entry['fields']={}
  for k in a.files:
   x,y=a[k],b[k];same=x.shape==y.shape and x.dtype==y.dtype and (np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes());v={'exact':bool(same),'shape':list(x.shape),'dtype':x.dtype.str}
   if not same and x.shape==y.shape and x.dtype.kind in 'fi':v['max_abs']=float(np.max(abs(x-y)))
   entry['fields'][k]=v
  entry['exact']=a.files==b.files and all(v['exact'] for v in entry['fields'].values())
 (r/'joblib_build4_final_report.json').write_text(json.dumps(report,indent=2));print(json.dumps({name:entry}),flush=True)
