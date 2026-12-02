import json,sys,importlib.util
from pathlib import Path
import numpy as np
from general_motion_retargeting.utils.lafan1 import load_lafan1_file
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh
p=Path(sys.argv[1]);out=Path(sys.argv[2]);d=read_bvh(p);frames,_=load_lafan1_file(p)
np.savez(out,offsets=d.offsets,parents=d.parents,quats=d.quats,pos=d.pos,global_pos=np.asarray([[f[n][0] for n in d.bones] for f in frames]),global_quat=np.asarray([[f[n][1] for n in d.bones] for f in frames]))
Path(str(out)+'.json').write_text(json.dumps(dict(bones=d.bones,frames=len(frames)),indent=2))
print(dict(frames=len(frames),bones=len(d.bones)))
spec=importlib.util.spec_from_file_location('converter',sys.argv[3]);converter=importlib.util.module_from_spec(spec);spec.loader.exec_module(converter)
from scipy.spatial.transform import Rotation as R
from smplx.joint_names import JOINT_NAMES
poses=np.zeros((len(frames),22,3),np.float64)
for f,frame in enumerate(frames):
 poses[f,0]=(R.from_quat(frame['Hips'][1],scalar_first=True)*converter.lafan_frame_offsets['Hips']).as_rotvec()
 for j,name in enumerate(JOINT_NAMES[1:22],1):
  name=converter.smplx_to_lafan_map[name];parent=d.bones[d.parents[d.bones.index(name)]]
  poses[f,j]=converter.get_smplx_local_joint(name,frame[name][1],parent,frame[parent][1])
np.savez(str(out)+'.poses.npz',poses64=poses)
