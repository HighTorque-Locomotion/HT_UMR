"""Original/native all-mode MJCF merging and compiled model comparison."""
import sys,json,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,mujoco
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
ref.ROOT=directory;ref.ELEMENTS_ROOT=directory
simple=directory/'simple.xml';simple.write_text('<mujoco><default><default class="ball"><geom type="sphere" size=".1"/></default></default><worldbody><light/><geom type="plane" size="0 0 .1"/><body name="base" childclass="ball"><freejoint name="root"/><geom name="visual" mass="1"/><site name="tip" pos="0 0 .1"/></body></worldbody><actuator><motor joint="root"/></actuator></mujoco>')
missing=directory/'missing_world.xml';missing.write_text('<mujoco><asset/></mujoco>')
g1=Path('/home/sunteng/HPXLoco_ht/GMR/assets/unitree_g1/g1_mocap_29dof.xml');piplus=repo/'assets/PiPlusPro/xml/PiPlusPro_S_12L10A2G2H1W_ZedMini.xml'
cases=[[],[('a',simple)],[('a',simple),('b',simple)],[('g1',g1),('pipluspro',piplus)],[('x',missing)]];reports=[]
def tree(path):
 def rec(n):return n.tag,dict(n.attrib),[rec(c) for c in n]
 return rec(ET.parse(path).getroot())
for i,entries in enumerate(cases):
 expected=directory/f'{i}_reference.xml';actual=directory/f'{i}_native.xml'
 try:ref.all_mode_scene_xml([dict(prefix=k,robot_xml=p) for k,p in entries],expected);ok=True
 except Exception:ok=False
 cmd=[str(binary),str(directory),str(actual)]
 for k,p in entries:cmd += [k,str(p)]
 native=subprocess.run(cmd,capture_output=True,text=True)
 assert ok==(native.returncode==0),(i,native.stderr)
 fields=[]
 if ok:
  assert tree(expected)==tree(actual),(i,'structure')
  a=mujoco.MjModel.from_xml_path(str(expected));b=mujoco.MjModel.from_xml_path(str(actual))
  for key in ['body_pos','body_quat','body_mass','body_inertia','geom_type','geom_pos','geom_quat','geom_size','geom_rgba','geom_group','geom_contype','geom_conaffinity','geom_dataid','mesh_vert','mesh_normal','mesh_face','tex_data','tex_type','tex_height','tex_width','mat_rgba','mat_texid','light_pos','light_dir','light_type','names','qpos0','jnt_qposadr']:
   av=getattr(a,key);bv=getattr(b,key)
   if isinstance(av,bytes):assert av==bv,(i,key)
   else:assert av.shape==bv.shape and av.dtype==bv.dtype and av.tobytes()==bv.tobytes(),(i,key)
   fields.append(key)
 reports.append(dict(case=i,success=ok,xml_structure_exact=ok,compiled_model_fields=fields))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
