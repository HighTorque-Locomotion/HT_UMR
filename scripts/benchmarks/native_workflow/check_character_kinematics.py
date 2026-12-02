"""Raw MJCF/PKL character FK oracle, including frozen failure behavior."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
root,binary,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import character_surface_retarget_common as ref
torch.set_num_threads(1)
xml=root/'assets/mimickit/humanoid.xml'
motion=root/'sample_data/humanoid_character/humanoid_spinkick.pkl'
sequence=ref.load_mimickit_motion_file(motion)
ids=np.arange(len(sequence['frames']),dtype=np.int32)
expected=ref.motion_body_transforms(sequence,ids,xml)
expected['body_matrix']=ref.quat_xyzw_to_matrix(expected['body_rot_xyzw'])
expected['body_names']=np.asarray(expected['body_names'])
np.savez(out/'reference.npz',**expected)
subprocess.run([str(binary),str(root),str(motion),str(xml),str(out/'native.npz')],check=True)
with np.load(out/'native.npz',allow_pickle=True) as actual:
 for key,x in expected.items():
  y=actual[key]
  assert x.shape==y.shape,(key,x.shape,y.shape)
  if x.dtype.kind in 'UO':assert x.tolist()==y.tolist(),key
  else:assert x.dtype==y.dtype and x.tobytes()==y.tobytes(),(key,float(np.max(np.abs(x-y))),int(np.count_nonzero(x!=y)))
report={'frames':len(ids),'fields':list(expected),'exact':True}
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
