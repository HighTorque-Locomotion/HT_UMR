"""Native viewer XML patching: XML structure plus compiled MuJoCo scene arrays."""
import sys,json,subprocess,os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np,mujoco
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
ref.ROOT=directory;ref.ELEMENTS_ROOT=directory
(directory/'meshes').mkdir();(directory/'meshes/tetra.obj').write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 4 2\nf 1 3 4\nf 2 4 3\n')
base='<mujoco><worldbody><body name="robot"><freejoint/><geom type="box" size=".1 .2 .3"/></body></worldbody></mujoco>'
cases=[base,base.replace('<worldbody>','<asset/><worldbody><light/><geom type="plane" size="0 0 .1"/>'),'<mujoco><asset><texture name="skybox" type="skybox" builtin="flat" width="32" height="32"/><material name="MatPlane"/></asset><worldbody/><worldbody><light/></worldbody></mujoco>',base.replace('<worldbody>','<compiler meshdir="meshes"/><asset><mesh name="tetra" file="tetra.obj"/></asset><worldbody>'),base.replace('<worldbody>','<asset><mesh name="tetra" file="meshes/tetra.obj"/></asset><worldbody>'),base.replace('<worldbody>','<asset><mesh name="tetra" file="/media/old/Elements/UMR/meshes/tetra.obj"/></asset><worldbody>'),'<mujoco><asset/></mujoco>','<mujoco><broken>','<mujoco><include file="missing.xml"/></mujoco>',base.replace('<worldbody>','<!-- comment --><worldbody>')]
paths=[]
for i,text in enumerate(cases):p=directory/f'case{i}.xml';p.write_text(text);paths.append(p)
paths.append(Path('/home/sunteng/HPXLoco_ht/GMR/assets/unitree_g1/g1_mocap_29dof.xml'))
paths.append(repo/'assets/PiPlusPro/xml/PiPlusPro_S_12L10A2G2H1W_ZedMini.xml')
def structure(n):return n.tag,sorted(n.attrib.items()),[structure(c) for c in n]
reports=[]
for i,path in enumerate(paths):
 if not path.exists():continue
 expected_path,temp=ref.patch_legacy_xml_paths(path)
 expected=expected_path.read_text();out=directory/f'native{i}.xml'
 subprocess.run([str(binary),str(path),str(directory),str(out)],check=True)
 actual=out.read_text()
 try:assert structure(ET.fromstring(expected))==structure(ET.fromstring(actual)),i
 except ET.ParseError:assert expected==actual,i
 if temp:Path(temp).unlink()
 fields=[]
 if i not in [2,6,7,8]:
  # Asset paths after patching are rooted at ref.ROOT, same as production temp XML.
  original_file=directory/f'expected{i}.xml';original_file.write_text(expected)
  a=mujoco.MjModel.from_xml_path(str(original_file));b=mujoco.MjModel.from_xml_path(str(out))
  for key in ['body_pos','body_quat','body_mass','body_inertia','geom_type','geom_pos','geom_quat','geom_size','geom_rgba','geom_group','geom_contype','geom_conaffinity','geom_dataid','mesh_vert','mesh_normal','mesh_face','tex_data','tex_type','tex_height','tex_width','mat_rgba','mat_texid','light_pos','light_dir','light_type','names']:
   av,bv=getattr(a,key),getattr(b,key)
   if isinstance(av,np.ndarray):assert av.shape==bv.shape and av.dtype==bv.dtype and av.tobytes()==bv.tobytes(),(i,key)
   else:assert av==bv,(i,key)
   fields.append(key)
 reports.append(dict(case=i,xml_structure_exact=True,model_fields=fields));print(json.dumps(reports[-1]),flush=True)
(directory/'report.json').write_text(json.dumps(reports,indent=2))
