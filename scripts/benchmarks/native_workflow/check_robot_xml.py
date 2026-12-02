import sys,json,tempfile,subprocess
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,sys.argv[2])
import retarget_smpl_to_humanoid_surface_vector_batch as original
count=0
with tempfile.TemporaryDirectory() as temporary:
 root=Path(temporary);original.ASSETS_ROOT=root/'assets';(root/'assets').mkdir();(root/'assets'/'mesh.stl').touch()
 cases=[
 '<mujoco><worldbody><body name="robot"><geom type="sphere" size=".1"/></body><geom name="floor" type="plane"/></worldbody></mujoco>',
 '<mujoco>\n<compiler meshdir="meshes" texturedir="textures"/>\n<asset><mesh name="m" file="part.stl"/><texture name="t" file="image.png"/></asset>\n<worldbody>\n<body name="b"><joint type="free"/></body>\n</worldbody>\n</mujoco>',
 '<mujoco><worldbody><body name="a"><freejoint/><body name="b"><freejoint/></body></body><geom name="object" mesh="m"/></worldbody></mujoco>',
 '<mujoco><!-- comment --><asset><mesh file="/old/assets/mesh.stl"/></asset><worldbody>\n<geom name="robot" mesh="m"/>\n<geom name="light" type="sphere"/>\n<body name="b"/>\n</worldbody></mujoco>',
 '<mujoco><worldbody><body name="a">text<freejoint/>tail</body></worldbody></mujoco>'
 ]
 for xml in cases:
  for policy in [{},{'add_freejoint_root':False},{'floating_root_body':'custom','floating_freejoint':'free'}]:
   source=root/'input.xml';source.write_text(xml);args=dict(robot_xml=str(source),out=str(root/'result.npz'),force_no_floating_root=False,config_data={'robot':{'name':'test','xml':str(source),'root_body':'a','xml_policy':policy}})
   expected_path=original.prepare_robot_xml(SimpleNamespace(**args));expected=expected_path.read_bytes();(root/'args.json').write_text(json.dumps(args));path=subprocess.check_output([sys.argv[1],str(root/'args.json'),str(root)],text=True).strip();actual=Path(path).read_bytes()
   assert str(expected_path)==path and expected==actual,(count,expected,actual)
   count+=1
print(json.dumps(dict(exact=True,cases=count)))
