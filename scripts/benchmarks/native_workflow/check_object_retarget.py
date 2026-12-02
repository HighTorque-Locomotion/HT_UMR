"""Complete trajectory result parity with object contact and collision terms."""
import csv,json,subprocess,sys
from pathlib import Path
import trimesh,numpy as np
binary,repo,base,assets,work=sys.argv[1:];p=Path(work);p.mkdir(parents=True,exist_ok=False)
mesh=trimesh.creation.box(extents=[.3,.25,.4]);mesh.export(p/'object.obj')
(p/'object.xml').write_text('<mujoco><asset><mesh name="fixture_object" file="object.obj"/></asset><worldbody><body name="fixture_object"><geom type="mesh" mesh="fixture_object" group="2" contype="0" conaffinity="0"/><geom type="box" size=".15 .125 .2" group="3"/></body></worldbody></mujoco>')
with (p/'object.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['px','py','pz','qx','qy','qz','qw']);w.writerows([.3+np.sin(i*.03)*.02,.1,.8,0,0,0,1] for i in range(37))
for name,soft,hard,size in [('contact',0.,False,'scaled'),('soft',3.,False,'original'),('hard',0.,True,'scaled')]:
 c=json.loads(Path(base).read_text());c['hsi_hoi']={'source_objects':[{'name':'fixture','xml':str(p/'object.xml'),'prop':str(p/'object.csv')}],'object':{'output_up':'z'}};c['solver'].update(object_contact_map_cost=2.,object_contact_map_threshold=.3,object_contact_map_samples=64,object_contact_map_max_points=12,robot_object_penetration_soft_cost=soft,robot_object_hard_constraint=hard,robot_object_hard_slack=True,robot_object_hard_slack_cost=1000.,robot_object_margin=.001,robot_object_threshold=.1,robot_object_max_pairs=16,retarget_object_size=size)
 config=p/(name+'.json');config.write_text(json.dumps(c,indent=2))
 subprocess.run([sys.executable,str(Path(__file__).with_name('check_soma_retarget.py')),binary,repo,str(config),c['correspondence']['slots'],assets,str(p/name)],check=True)
print(json.dumps(dict(exact=True,cases=3,frames_per_case=37,fields=12)))
