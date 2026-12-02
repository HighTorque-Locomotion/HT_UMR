"""Compare XML object namespace, freejoint, alpha and mesh-scale transforms."""
import sys,json,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
binary,repo,directory=map(Path,sys.argv[1:]);directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False);binary=binary.resolve()
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
(directory/'meshes').mkdir();(directory/'meshes/a.obj').write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
base='<mujoco><compiler meshdir="meshes"/><asset><mesh name="mesh" file="a.obj" scale="2"/><material name="mat" rgba="1 0 0 1"/></asset><worldbody><body name="item"><geom name="shape" type="mesh" mesh="mesh" material="mat" rgba="0.123456789 0.2 0.3 0.8"/></body></worldbody></mujoco>'
cases=[base,base.replace('<geom name','<freejoint name="free"/><geom name'),base.replace('<geom name','<joint name="free" type="free"/><geom name'),base.replace('<geom name','<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/><geom name'),base.replace('scale="2"','scale="1.234567891 2 3"'),base.replace('<body name="item">','<body name="item"><body name="nested"><geom name="nested_geom" size=".1"/></body>'),base.replace('meshdir="meshes"','meshdir="missing"').replace('file="a.obj"','file="meshes/a.obj"'),'<mujoco><worldbody><body><geom size=".1"/></body></worldbody></mujoco>','<mujoco><asset/></mujoco>']
def structure(text):
 def recurse(n):return n.tag,dict(n.attrib),[recurse(c) for c in n]
 return recurse(ET.fromstring('<wrap>'+text+'</wrap>'))
reports=[]
for i,text in enumerate(cases):
 path=directory/f'{i}.xml';path.write_text(text);out=directory/f'{i}.json'
 try:
  asset,body,free,info=ref.xml_object_fragments(path,2,'robot',.43,.73);ok=True
 except Exception:ok=False
 run=subprocess.run([str(binary),str(path),'2','robot','.43','.73',str(out)],capture_output=True,text=True)
 assert ok==(run.returncode==0),(i,run.stderr)
 if ok:
  got=json.loads(out.read_text());assert structure(asset)==structure(got['asset_xml']),(i,'asset');assert structure(body)==structure(got['body_xml']),(i,'body');assert free==got['freejoint_name'];assert info['prefix']==got['prefix']
 reports.append(dict(case=i,success=ok,xml_structure_exact=ok,error_matches=not ok))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
