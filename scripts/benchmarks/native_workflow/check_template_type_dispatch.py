"""Preserve original retarget template dispatch, distinct from dataset model types."""
import json,sys,subprocess,shutil
from pathlib import Path
import numpy as np
binary,repo,base,directory=map(Path,sys.argv[1:]);directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
reports=[]
for kind in ['smpl','smplh']:
 p=directory/kind;p.mkdir();c=json.loads(base.read_text());c['smpl_template']['type']=kind
 c['correspondence']['slots']=str(Path(c['correspondence']['train']['out_dir'])/'correspondence_slots_final.npz')
 c['motion']['max_frames']=13
 c['retarget'].update(decoupled_source_preprocess=False,stream_chunk_frames=0,smplx_device='cpu');c['retarget'].pop('source_feature_cache_root',None)
 config=p/'config.json';config.write_text(json.dumps(c))
 for label,command in [('reference',[sys.executable,str(repo/'scripts/retarget_smpl_to_humanoid_surface_vector.py')]),('native',[str(binary),'retarget','--root',str(repo)])]:
  with (p/(label+'.log')).open('w') as log:subprocess.run(command+['--config',str(config),'--out',str(p/'result.npz')],stdout=log,stderr=subprocess.STDOUT,check=True)
  shutil.copy2(p/'result.npz',p/(label+'.npz'))
 with np.load(p/'reference.npz',allow_pickle=True) as a,np.load(p/'native.npz',allow_pickle=True) as b:
  assert a.files==b.files
  for k in a.files:assert a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and (np.array_equal(a[k],b[k]) if a[k].dtype.hasobject else a[k].tobytes()==b[k].tobytes()),(kind,k)
  reports.append(dict(template_type=kind,body_model='smplx',fields=len(a.files),exact=True))
  print(json.dumps(reports[-1]),flush=True)
(directory/'report.json').write_text(json.dumps(reports,indent=2))
