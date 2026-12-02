"""Offline NR BVH track/FK oracle; raw FBX integration is a separate gate."""
import sys,json,subprocess,itertools
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
binary,repo,directory=sys.argv[1:];sys.path.insert(0,repo+'/scripts');import nr_source as ref
p=Path(directory).resolve();p.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(823)
for case,order in enumerate(['XYZ','ZXY','ZYX','XYX','X','ZX','']):
 names=['Hips','LeftArm','Missing'];parents=np.array([-1,0,1],np.int32)
 asset=dict(bone_match_names=np.array(names),bone_parents=parents,bone_rest_positions=rng.normal(size=(3,3)).astype(np.float32),bone_rest_quaternions=Rotation.random(3,random_state=rng).as_quat().astype(np.float32),bone_rest_scales=rng.uniform(.8,1.2,(3,3)).astype(np.float32),bone_parent_world=np.tile(np.eye(4,dtype=np.float32),(3,1,1)))
 asset.update(positions=rng.normal(size=(73,3)).astype(np.float32),skin_indices=rng.integers(0,3,(73,4),dtype=np.int32),skin_weights=rng.uniform(0,1,(73,4)).astype(np.float32),bone_inverse_matrices=np.tile(np.eye(4,dtype=np.float32),(3,1,1)),bind_matrix=np.eye(4,dtype=np.float32),bind_matrix_inverse=np.eye(4,dtype=np.float32),mesh_matrix_world=np.eye(4,dtype=np.float32))
 asset['bone_inverse_matrices'][:,:3,3]=rng.normal(size=(3,3));asset['bind_matrix'][:3,3]=[.1,.2,.3];asset['mesh_matrix_world'][:3,:3]=Rotation.random(random_state=rng).as_matrix()
 asset['bone_parent_world'][0,:3,3]=[10,20,30];root=p/str(case);root.mkdir();np.savez(root/'asset.npz',**asset)
 channels=['Xposition','Yposition','Zposition']+[axis+'rotation' for axis in order];joint=['Zrotation','Xrotation','Yrotation'];width=len(channels)+len(joint);values=rng.uniform(-180,180,(7,width));text='HIERARCHY\nROOT Hips\n{\nOFFSET 1 2 3\nCHANNELS '+str(len(channels))+' '+' '.join(channels)+'\nJOINT LeftArm\n{\nOFFSET 4 5 6\nCHANNELS 3 '+' '.join(joint)+'\nEnd Site\n{\nOFFSET 0 3 0\n}\n}\n}\nMOTION\nFrames: 7\nFrame Time: 0.016666666666666666\n'+'\n'.join(' '.join(repr(float(v)) for v in row) for row in values)+'\n';bvh=root/'motion.bvh';bvh.write_text(text)
 nodes,motion,time=ref._parse_bvh(bvh);frames=np.array([0,6,-1,1],np.int32);expected={}
 for name,(pos,quat) in ref._bvh_local_tracks(nodes,motion,frames).items():expected[name+'/positions']=pos;expected[name+'/quaternions']=quat
 expected['vertices']=ref._skin_vertex_ids(asset,ref._bone_world_matrices(asset,dict(nr_bvh_path=str(bvh)),frames),np.arange(73,dtype=np.int32))
 faces=np.array([[0,1,2],[5,6,7],[0,0,0],[72,3,1]],np.int32);bary=np.array([[.2,.3,.5],[1.,0.,0.],[.4,.4,.2],[-.2,.8,.4]],np.float32)
 ref.load_fbx_asset=lambda _:asset
 pts,nrm,jnt=ref.skin_surface_binding(dict(nr_fbx_path='unused',nr_bvh_path=str(bvh)),frames,faces,dict(face_ids=np.arange(4,dtype=np.int32),bary=bary),chunk_size=2)
 expected.update(surface_points=pts,surface_normals=nrm,surface_joints=jnt)
 template=asset['positions']*.01;vectors=np.array([[1,.2,-.3],[0,0,0],[.2,.4,.8],[-.7,.4,.1]],np.float32)
 expected['surface_targets']=ref.transport_surface_vectors(dict(nr_fbx_path='unused',nr_bvh_path=str(bvh)),frames,template,faces,dict(face_ids=np.arange(4,dtype=np.int32)),vectors,chunk_size=2)
 expected.update(world=ref._bone_world_matrices(asset,dict(nr_bvh_path=str(bvh)),frames),values=motion,names=np.array([n['name'] for n in nodes]),parents=np.array([n['parent'] for n in nodes],np.int32),starts=np.array([n['channel_start'] for n in nodes],np.int32),offsets=np.array([n['offset'] for n in nodes]),frame_time=np.array(time))
 subprocess.run([binary,str(root/'asset.npz'),str(bvh),str(root/'actual.npz')],check=True)
 with np.load(root/'actual.npz') as actual:
  assert list(expected)==actual.files,(list(expected),actual.files)
  for k,a in expected.items():
   b=actual[k];assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(case,k,np.max(np.abs(a-b)) if a.dtype.kind in 'fi' else '')
 print(json.dumps(dict(case=case,order=order,exact=True,fields=len(expected))),flush=True)
