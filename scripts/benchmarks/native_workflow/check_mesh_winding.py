import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np,trimesh
sys.path.insert(0,sys.argv[2]+'/scripts')
from humanoid_retarget_pipeline_hsi_hoi import repair_obj_face_winding
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for case in range(6):
  mesh=trimesh.creation.box() if case<3 else trimesh.creation.icosphere(subdivisions=1)
  if case==0:mesh.invert()
  elif case==1:mesh.faces[::2]=np.fliplr(mesh.faces[::2])
  elif case==2:
   other=mesh.copy().apply_translation([2,0,0]);other.invert();mesh=trimesh.util.concatenate([mesh,other])
  else:
   mesh.faces[::3]=np.fliplr(mesh.faces[::3])
   if case==4:mesh.update_faces(np.arange(len(mesh.faces)-3))
   if case==5:mesh.vertices=mesh.vertices*np.array([1e-4,1e4,1.])+np.array([2e3,-30.,.1])
  text=trimesh.exchange.obj.export_obj(mesh,include_normals=False,include_color=False)
  a=p/'a.obj';b=p/'b.obj';a.write_text(text);b.write_text(text)
  expected=repair_obj_face_winding(a)
  actual=int(subprocess.check_output([sys.argv[1],str(b)],text=True).strip())
  assert actual==expected and a.read_bytes()==b.read_bytes(),(case,actual,expected)
  print(json.dumps(dict(exact=True,case=case,flipped=actual)),flush=True)
