"""Complete object contact-source preprocessing: all numerical fields exact."""
import csv,json,subprocess,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,trimesh
binary,repo=sys.argv[1:];sys.path.insert(0,str(Path(repo)/'scripts'))
from retarget_smpl_to_humanoid_surface_vector import load_object_contact_source
rng=np.random.default_rng(321)
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp);mesh=trimesh.creation.icosphere(subdivisions=1,radius=1.234);mesh.vertices += [.123456789,.234567891,.345678912];mesh.export(p/'mesh.obj')
 (p/'object.xml').write_text('<mujoco><asset><mesh name="obj" file="mesh.obj" scale="1.1 0.9 1.05"/></asset><worldbody><body pos="0.1 0.2 0.3" euler="10 20 30"><geom type="mesh" mesh="obj" group="2" contype="0" conaffinity="0"/></body></worldbody></mujoco>')
 motion=rng.normal(size=(17,7))
 with (p/'prop_mesh.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['px','py','pz','qx','qy','qz','qw']);w.writerows(motion)
 frames=np.array([0,1,4,10,16,18],np.int32);source=rng.normal(size=(6,24,3)).astype(np.float32);np.savez(p/'input.npz',frames=frames,source=source)
 subprocess.run([binary,"--empty-template",str(p/"prop_mesh.csv")],check=True)
 cases=[]
 for kind in ['obj','xml']:
  for size in ['original','scaled']:
   cfg={'hsi_hoi':{'source_objects':[{'name':'fixture','obj':str(p/'mesh.obj'),'prop':str(p/'prop_mesh.csv')}],'object':{'output_up':'y','ground_align':(' off ' if size=='original' else True),'convert_y_up':(' false ' if size=='original' else True),'floor_y':.123456789,'ground_offset':-.03456789}}}
   if kind=='xml':cfg['hsi_hoi']['source_objects'][0]['xml']=str(p/'object.xml')
   args=dict(config_data=cfg,data=str(p),object_contact_map_cost=10.,robot_object_hard_constraint=False,robot_object_penetration_soft_cost=0.,retarget_object_size=size,object_contact_map_samples=64,seed=17,object_contact_map_snap_threshold=.8,object_contact_map_threshold=.9,object_contact_map_max_points=128)
   x=load_object_contact_source(SimpleNamespace(**args),frames,source,.789123,0.);(p/'args.json').write_text(json.dumps(args))
   subprocess.run([binary,str(p/'args.json'),str(p/'input.npz'),repo,str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as a:
    for k in a.files:
     v=x[k];y=a[k];assert v.dtype==y.dtype and v.shape==y.shape and v.tobytes()==y.tobytes(),(kind,size,k,float(np.max(abs(v-y))),int(np.count_nonzero(v!=y)))
   cases.append(dict(kind=kind,size=size))
 print(json.dumps(dict(exact=True,cases=cases,fields=9)))
