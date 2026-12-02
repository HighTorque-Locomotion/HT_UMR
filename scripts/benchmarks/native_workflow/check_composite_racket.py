import sys,json,subprocess
from pathlib import Path
import numpy as np,trimesh
from scipy.spatial.transform import Rotation
sys.path.insert(0,sys.argv[2]+'/scripts')
import retarget_composite_racket as ref
from smpl_surface_retarget_common import bind_points_to_mesh
binary,repo,directory=sys.argv[1:];p=Path(directory);p.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(843)
for case,up in enumerate(('y','z')):
 root=p/str(case);root.mkdir();body=trimesh.creation.box(extents=[.4,1.2,.3]);racket=trimesh.creation.box(extents=[.4,.5,.03]);local=np.asarray(racket.vertices,np.float32);world=local+np.array([.9,.8,.1],np.float32);center=np.array([.1,.2,.3],np.float32);joints=np.zeros((55,3),np.float32);joints[3]=center
 body_vertices=np.asarray(body.vertices,np.float32);body_faces=np.asarray(body.faces,np.int32);faces=np.asarray(racket.faces,np.int32)
 slots=np.concatenate([body_vertices,world-center,np.mean((world-center)[faces],axis=1)],axis=0).astype(np.float32);n=len(slots);f=13;frames=np.arange(-2,24,2,dtype=np.int32)
 source=rng.normal(size=(f,n,3)).astype(np.float32);normals=rng.normal(size=source.shape).astype(np.float32);tn=rng.normal(size=(n,3)).astype(np.float32);parts=rng.integers(0,19,size=n,dtype=np.int32);targets=rng.normal(size=source.shape).astype(np.float32);rn=rng.normal(size=(n,3)).astype(np.float32)
 transforms=np.tile(np.eye(4,dtype=np.float32),(17,1,1));transforms[:,:3,:3]=Rotation.random(17,random_state=rng).as_matrix();transforms[:,:3,3]=rng.normal(size=(17,3));np.savez(root/'body.npz',joints_world=joints);np.savez(root/'racket.npz',vertices_world=world,vertices_local_m=local,faces=faces,coordinate_up=up);np.savez(root/'motion.npz',mesh_world_transforms=transforms,frame_offset=3,coordinate_up=up)
 np.savez(root/'input.npz',slots=slots,body_vertices=body_vertices,body_faces=body_faces,source=source,normals=normals,parts=parts,tpose_normals=tn,frames=frames,normal_targets=targets,robot_normals=rn)
 s,no,pa,tno,state=ref.bind_composite_racket_source(slot_points=slots,body_template_vertices=body_vertices,body_template_faces=body_faces,body_source_slots=source,body_source_normals=normals,body_slot_part_ids=parts,body_tpose_normals=tn,body_binding={},template_center=center,frame_ids=frames,source_up=up,ground_z=.123456,source_scale=.789123,source_tpose_path=root/'body.npz',tpose_path=root/'racket.npz',trajectory_path=root/'motion.npz',bind_points_to_mesh=bind_points_to_mesh)
 expected=dict(source=s,normals=no,parts=pa,tpose_normals=tno,normal_targets=ref.transport_composite_racket_normals(targets,rn,state))
 for k,v in state.items():
  if isinstance(v,np.ndarray):expected[k]=v
 contact=ref.build_composite_racket_contact_source(source_slots=s,racket_slot_ids=state['racket_slot_ids'][::2],state=state,threshold=.3,snap_threshold=.05,max_points=128)
 for k,v in contact.items():
  if isinstance(v,np.ndarray):expected['contact_'+k]=v
 subprocess.run([binary,str(root/'input.npz'),str(root/'body.npz'),str(root/'racket.npz'),str(root/'motion.npz'),up,str(root/'actual.npz')],check=True)
 with np.load(root/'actual.npz') as actual:
  assert set(expected)==set(actual.files),(set(expected),set(actual.files))
  for k,a in expected.items():
   b=actual[k];assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(case,k,float(np.max(np.abs(a-b))))
 print(json.dumps(dict(case=case,up=up,fields=len(expected),exact=True)),flush=True)
