import os, sys, json, io, zlib, pickle, subprocess, hashlib, pathlib, tempfile
import numpy as np, joblib
root=pathlib.Path('/home/sunteng/HPXLoco_ht/native_full_20261201')
ref=pathlib.Path('/home/sunteng/HPXLoco_ht/native_exact_20261201/repo')
out=pathlib.Path(tempfile.mkdtemp(prefix='joblib_collection_audit_',dir=root))
sys.path[:0]=[str(ref/'scripts'),str(ref)]
import smpl_surface_retarget_common as original
motions={k:dict(pose_aa=np.full((3,66),value,np.float32),trans_orig=np.full((3,3),value,np.float32),beta=np.zeros(10,np.float32),gender='neutral',fps=30.) for k,value in [('first',0.),('second',0.1)]}
blob=io.BytesIO();joblib.dump(motions,blob)
files={'joblib':blob.getvalue(),'outer_zlib_joblib':zlib.compress(blob.getvalue()),'pickle':pickle.dumps(motions,protocol=4)}
report={'reference_commit':'66441b7 (frozen export; module hash recorded)', 'reference_module_sha256':hashlib.sha256(pathlib.Path(original.__file__).read_bytes()).hexdigest(),'original_module':original.__file__,'output':str(out),'cases':[]}
for name,data in files.items():
 p=out/(name+'.pkl');p.write_bytes(data)
 for key,index in [('second',0),('',1)]:
  collection,fmt=original.load_motion_collection(p)
  chosen,seq=original.select_sequence(collection,key,index)
  cmd=[str(root/'parallel_build/umr-test-motion'),str(p),'-',str(out/(name+('_key' if key else '_index')+'.npz')),'cpu',key,str(index)]
  r=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
  report['cases'].append({'input':str(p),'sha256':hashlib.sha256(data).hexdigest(),'key':key,'index':index,'original_key':chosen,'original_format':fmt,'original_value':float(seq['pose_aa'][0,0]),'native_cmd':cmd,'native_returncode':r.returncode,'native_output':r.stdout})
config=out/'config.json';config.write_text(json.dumps({'robot':{'name':'g1','xml':'missing.xml','root_body':'pelvis'},'motion':{'data':str(out/'outer_zlib_joblib.pkl'),'seq_key':'second'}}))
cmd=[str(root/'parallel_build/umr-native'),'retarget','--root',str(out),'--config',str(config)]
r=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
report['public_retarget']={'cmd':cmd,'returncode':r.returncode,'output':r.stdout}
report['native_sha256']=hashlib.sha256((root/'parallel_build/umr-native').read_bytes()).hexdigest()
report['confirmed']=all(c['original_key']=='second' and c['native_returncode']!=0 and 'Invalid NPZ archive' in c['native_output'] for c in report['cases']) and 'Invalid NPZ archive' in r.stdout
(out/'report.json').write_text(json.dumps(report,indent=2));(out/'reproduce.py').write_bytes(pathlib.Path(__file__).read_bytes())
print(json.dumps({'report':str(out/'report.json'),'confirmed':report['confirmed'],'cases':len(report['cases']),'public_returncode':r.returncode}))
