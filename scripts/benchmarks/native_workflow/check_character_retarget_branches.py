"""Offline full-motion Character retarget option differential matrix."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
root,binary,source_config,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import humanoid_retarget_pipeline_character as ref
config=ref.absolutize_paths(ref.load_character_config(source_config))
runtime=ref.write_runtime_config(config,out)
slots=ref.character_slots_out(config)
cases={
 'default':[], 'chunk1':['--stream-chunk-frames','1'],
 'chunk17':['--stream-chunk-frames','17'],
 'direct_normals':['--surface-normal-cost-mode','direct'],
 'no_ground':['--source-ground-align','none'],
 'contacts':['--ground-contact-anchor-cost','2','--self-contact-map-cost','1','--self-contact-map-threshold','.12'],
 'no_projection':['--no-project-robot-slots'],
 'explicit_heights':['--source-height','1.7','--robot-height','1.3'],
 'slice':['--start','3','--end','73','--stride','2'],
 'floating_disabled':['--force-no-floating-root'],
}
reports=[]
for name,extra in cases.items():
 folder=out/name;folder.mkdir();target=folder/'result.npz'
 args=['--config',str(runtime),'--slots',str(slots),'--out',str(target),*extra]
 expected=None;codes=[]
 for label,command in [('reference',[sys.executable,str(root/'scripts/retarget_character_to_humanoid_surface_vector.py')]),('native',[str(binary),'character-retarget','--root',str(root)])]:
  with (folder/(label+'.log')).open('w') as log:
   p=subprocess.run(command+args,stdout=log,stderr=subprocess.STDOUT)
  codes.append(p.returncode)
  if p.returncode==0:
   with np.load(target,allow_pickle=True) as z:data={k:z[k] for k in z.files}
   if label=='reference':expected=data;target.unlink()
   else:
    assert expected is not None and list(data)==list(expected),(name,'fields')
    for k,x in expected.items():
     y=data[k];assert x.shape==y.shape and x.dtype==y.dtype,(name,k,'schema')
     assert x.tolist()==y.tolist() if x.dtype.hasobject else x.tobytes()==y.tobytes(),(name,k,'values')
 assert (codes[0]==0)==(codes[1]==0),(name,codes)
 reports.append({'fixture':name,'argv':extra,'exact' if codes[0]==0 else 'both_rejected':True,'frames':len(expected['frame_ids']) if expected is not None and 'frame_ids' in expected else None})
 (out/'report.json').write_text(json.dumps(reports,indent=2)+'\n');print(reports[-1],flush=True)
