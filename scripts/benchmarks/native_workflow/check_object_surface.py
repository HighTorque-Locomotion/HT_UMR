"""Raw OBJ/MJCF first-hit object sampling against unchanged original helpers."""
import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np,trimesh
binary,repo=sys.argv[1:];sys.path.insert(0,str(Path(repo)/'scripts'))
from retarget_smpl_to_humanoid_surface_vector import object_points_from_obj,object_points_from_mjcf
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp);mesh=trimesh.creation.icosphere(subdivisions=1,radius=1.234);mesh.vertices += [.123456789,.234567891,.345678912];mesh.export(p/'mesh.obj')
 (p/'object.xml').write_text('<mujoco><asset><mesh name="obj" file="mesh.obj" scale="1.1 0.9 1.05"/></asset><worldbody><body pos="0.1 0.2 0.3" euler="10 20 30"><geom type="mesh" mesh="obj" group="2" contype="0" conaffinity="0"/><geom type="box" size="1 1 1"/></body></worldbody></mujoco>')
 cases=[]
 for suffix in ['obj','xml']:
  for up,conv,scale,count in [('y',True,.789123,64),('z',False,1.,32),('y',True,.9,0)]:
   path=p/('mesh.obj' if suffix=='obj' else 'object.xml')
   x=object_points_from_obj(path,up,conv,count,17,.01,scale) if suffix=='obj' else object_points_from_mjcf(path,count,17,scale)
   subprocess.run([binary,str(path),up,str(int(conv)),str(count),'17','.01',str(scale),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as z:
    y=z['points'];assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(suffix,up,count,x.shape,y.shape,float(np.max(abs(x-y))),int(np.count_nonzero(x!=y)))
   cases.append(dict(source=suffix,up=up,count=count))
 print(json.dumps(dict(exact=True,cases=cases)))
