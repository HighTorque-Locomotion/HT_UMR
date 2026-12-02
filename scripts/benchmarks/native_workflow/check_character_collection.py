"""Differential raw PKL / YAML source selection, including reference failures."""
import json,pickle,subprocess,sys
from pathlib import Path
import numpy as np
root,binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import character_surface_retarget_common as ref
motion=root/'sample_data/humanoid_character/humanoid_spinkick.pkl'
with motion.open('rb') as f:payload=pickle.load(f)
cases=[motion]
for name,data in [('float64',dict(payload,frames=np.asarray(payload['frames'],np.float64))),('lists',dict(payload,frames=np.asarray(payload['frames']).tolist())),('default_loop',{'frames':payload['frames'],'fps':payload['fps']}),('missing_fps',{'frames':payload['frames']}),('missing_frames',{'fps':30})]:
 file=out/(name+'.pkl');file.write_bytes(pickle.dumps(data,protocol=4));cases.append(file)
yaml_cases={'redirect':{'env_name':'view_motion','motion_file':str(motion)},'nested':{'env_name':'view_motion','motion_file':'redirect.yaml'},'missing_redirect':{'env_name':'view_motion'},'bad_redirect':{'env_name':'view_motion','motion_file':42},'dataset_original_bug':{'motions':[{'file':str(motion)}]},'empty':{'motions':[]},'dict_motions':{'motions':{'x':1}},'str_motions':{'motions':'abc'},'skip':{'motions':[None,3,{}, {'file':''}]},'null_motions':{'motions':None},'int_motions':{'motions':3},'unknown':{},'null':None}
for name,data in yaml_cases.items():
 file=out/(name+'.yaml');file.write_text(json.dumps(data));cases.append(file)
reports=[]
for i,file in enumerate(cases):
 try: collection,_=ref.load_mimickit_motion_collection(file);error=None
 except Exception as e:error=type(e).__name__
 target=out/(str(i)+'.npz')
 proc=subprocess.run([str(binary),str(root),str(file),str(target)],capture_output=True,text=True,check=True)
 actual=json.loads(proc.stdout)
 assert actual.get('error')==error,(file,error,actual)
 if error is None:
  with np.load(target,allow_pickle=True) as data:
   assert data['names'].tolist()==list(collection),(file,'names')
   for j,(_,s) in enumerate(collection.items()):
    for k in ['frames','fps','loop_mode','source_file']:
     x=np.asarray(s[k]);y=data[f'{j}/{k}']
     assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(file,k,x.dtype,y.dtype)
 reports.append({'input':file.name,'error':error,'exact':True})
(out/'report.json').write_text(json.dumps(reports,indent=2)+'\n');print(len(reports),'cases exact',flush=True)
