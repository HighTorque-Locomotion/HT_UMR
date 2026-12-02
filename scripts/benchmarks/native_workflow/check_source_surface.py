import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2])
from retarget_smpl_to_humanoid_surface_vector_batch import source_slots_and_normals_for_vertices,source_face_rotations_for_vertices
import smpl_surface_retarget_common as common
from retarget_body_segment_surface import transport_tpose_robot_normals
rng=np.random.default_rng(1902);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for n in [1,24,256,4096]:
  for mode in range(3):
   reference=rng.normal(size=(100,3)).astype(np.float32);vertices=(reference+rng.normal(size=(100,3))*.1).astype(np.float32)
   faces=rng.integers(0,100,size=(200,3),dtype=np.int32);ids=rng.integers(0,200,size=n,dtype=np.int32);bary=rng.random((n,3),dtype=np.float32);bary/=bary.sum(axis=1,keepdims=True)
   if mode==1: vertices=np.round(vertices)
   if mode==2: vertices[:]=0
   binding=dict(face_ids=ids,bary=bary)
   points,normals=source_slots_and_normals_for_vertices(vertices[None],faces,binding)
   rotations=source_face_rotations_for_vertices(vertices[None],reference,faces,binding)
   robot_normals=rng.normal(size=(n,3)).astype(np.float32)
   targets=transport_tpose_robot_normals(robot_normals,binding,reference,faces,vertices[None])[0]
   np.savez(p/'in.npz',robot_normals=robot_normals,vertices=vertices,reference=reference,faces=faces,face_ids=ids,bary=bary)
   subprocess.run([sys.argv[1],str(p/'in.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    centered,_,center=common.center_smplx_template(vertices,vertices,'bbox_ratio_0.37')
    for key,value in dict(targets=targets,points=points[0],normals=normals[0],rotations=rotations[0],soma=common.source_points_to_retarget_frame(vertices,'soma'),yup=common.source_points_to_retarget_frame(vertices,'smplx','y'),centered=centered,center=center).items():
     assert value.shape==actual[key].shape and value.tobytes()==actual[key].tobytes(),(n,mode,key,np.max(np.abs(value-actual[key])))
   count+=1
print(json.dumps(dict(exact=True,cases=count)))
