"""Offline native LAFAN hierarchy/FK/offset pose checks against pinned GMR."""
import importlib.util,json,subprocess,sys,itertools
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from general_motion_retargeting.utils.lafan1 import load_lafan1_file
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh
from smplx.joint_names import JOINT_NAMES
binary,converter_path,bvh,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
spec=importlib.util.spec_from_file_location('converter',converter_path);ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
text=bvh.read_text();lines=text.splitlines();idx=next(i for i,l in enumerate(lines) if l.startswith('Frame Time:'));header=lines[:idx+1];width=len(lines[idx+1].split());rng=np.random.default_rng(544)
reports=[]
for case,order in enumerate(list(itertools.permutations('XYZ')) + [('Z','Y','X')]):
 p=out/f'{case}.bvh';h=[l.replace('Zrotation Yrotation Xrotation',' '.join(x+'rotation' for x in order)) for l in header];h=[('Frames: 4' if l.startswith('Frames:') else l) for l in h];data=rng.uniform(-179,179,(4,width));data[0,3:]=0.;data[1,3:]=180.;data[2,3:]=-0.;p.write_text('\n'.join(h)+ '\n'+'\n'.join(' '.join(map(repr,row.tolist())) for row in (data[:3] if case==6 else data))+'\n')
 d=read_bvh(p);frames,_=load_lafan1_file(p);expected=dict(offsets=d.offsets,parents=d.parents,quats=d.quats,pos=d.pos,global_pos=np.asarray([[f[n][0] for n in d.bones] for f in frames]),global_quat=np.asarray([[f[n][1] for n in d.bones] for f in frames]));poses=np.zeros((len(frames),22,3),np.float64)
 for f,frame in enumerate(frames):
  poses[f,0]=(R.from_quat(frame['Hips'][1],scalar_first=True)*ref.lafan_frame_offsets['Hips']).as_rotvec()
  for j,name in enumerate(JOINT_NAMES[1:22],1):
   name=ref.smplx_to_lafan_map[name];parent=d.bones[d.parents[d.bones.index(name)]];poses[f,j]=ref.get_smplx_local_joint(name,frame[name][1],parent,frame[parent][1])
 dest=out/f'{case}.npz';subprocess.run([str(binary),str(p),str(dest)],check=True)
 with np.load(dest) as actual:
  for key,a in expected.items():
   b=actual[key];assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),(case,key,float(np.max(np.abs(a-b))))
 with np.load(str(dest)+'.poses.npz') as actual:assert actual['poses64'].tobytes()==poses.tobytes(),(case,'poses64',float(np.max(abs(actual['poses64']-poses))))
 assert json.loads(Path(str(dest)+'.json').read_text())==dict(bones=d.bones,frames=len(frames))
 reports.append(dict(order=''.join(order),frames=4,fields=7,exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)

errors=[]
for case in ('zero_frames','unequal_widths','nan_rotation'):
 p=out/(case+'.bvh');h=[('Frames: 0' if case=='zero_frames' else 'Frames: 2') if l.startswith('Frames:') else l for l in header];rows=[lines[idx+1].split(),lines[idx+2].split()]
 if case=='zero_frames':rows=[]
 elif case=='unequal_widths':rows[0].pop();rows[1].append('0')
 else:rows[0][3]='nan'
 p.write_text('\n'.join(h)+'\n'+'\n'.join(' '.join(row) for row in rows)+('\n' if rows else ''))
 try:
  d=read_bvh(p);frames,_=load_lafan1_file(p)
  for f in frames:R.from_quat(f['Hips'][1],scalar_first=True)
 except Exception as error:expected=type(error).__name__
 else:raise AssertionError(('reference accepted malformed input',case))
 result=subprocess.run([str(binary),str(p),str(out/(case+'.npz'))],capture_output=True,text=True)
 assert result.returncode!=0,(case,expected)
 errors.append(dict(case=case,reference_error=expected,native_rejected=True))
(out/'errors.json').write_text(json.dumps(errors,indent=2));print(errors)
