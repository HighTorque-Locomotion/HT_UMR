"""Surface sampling differential oracle, including random stream and FPS."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2])
from build_correspondence_ae_dataset import sample_surface
rng=np.random.default_rng(9381)
count=0
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    for nf in [4,129,513]:
        vertices=rng.normal(size=(nf+2,3)).astype(np.float32)
        faces=np.array([[i,i+1,i+2] for i in range(nf)],np.int32)
        np.savez(p/'input.npz',vertices=vertices,faces=faces)
        for n,over,seed,weight,power in [(1,1,0,0,1),(32,3,71,0,1),(128,8,12,.7,1.3),(64,2,111,1,0)]:
            points,ids=sample_surface(vertices,faces,n,seed,oversample_ratio=over,curvature_weight=weight,curvature_power=power)
            subprocess.run([sys.argv[1],str(p/'input.npz'),str(p/'output.npz'),str(n),str(seed),str(over),str(weight),str(power),'none'],check=True)
            actual=np.load(p/'output.npz')
            for key,expected in [('points',points),('faces',ids)]:
                got=actual[key]
                assert expected.dtype==got.dtype and expected.shape==got.shape and expected.tobytes()==got.tobytes(),(nf,n,weight,key,np.max(abs(expected-got)))
            count+=1
print(json.dumps(dict(exact=True,cases=count)))
import trimesh
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    meshes=[trimesh.creation.box(),trimesh.creation.icosphere(subdivisions=2),trimesh.util.concatenate([trimesh.creation.box(),trimesh.creation.box(extents=[.85,.85,.85])])]
    for mesh in meshes:
        np.savez(p/'input.npz',vertices=mesh.vertices,faces=mesh.faces.astype(np.int32))
        for method in ['normal_occlusion','first_hit']:
            points,ids=sample_surface(mesh.vertices,mesh.faces,64,71,oversample_ratio=3,exterior_only=True,exterior_method=method)
            subprocess.run([sys.argv[1],str(p/'input.npz'),str(p/'output.npz'),'64','71','3','0','1',method],check=True)
            actual=np.load(p/'output.npz')
            for key,expected in [('points',points),('faces',ids)]:
                got=actual[key]
                assert expected.dtype==got.dtype and expected.shape==got.shape and expected.tobytes()==got.tobytes(),(len(mesh.faces),method,key,np.max(abs(expected-got)))
            count+=1
print(json.dumps(dict(exact=True,cases=count)))
if len(sys.argv)>3:
    data=np.load(sys.argv[3],allow_pickle=True)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        for i in range(len(data['names'])):
            vertices=data[f'mesh_vertices_{i}'];faces=data[f'mesh_faces_{i}']
            np.savez(p/'input.npz',vertices=vertices,faces=faces)
            exterior=i==len(data['names'])-1
            points,ids=sample_surface(vertices,faces,256,71,oversample_ratio=8,exterior_only=exterior,exterior_method='first_hit')
            subprocess.run([sys.argv[1],str(p/'input.npz'),str(p/'output.npz'),'256','71','8','0','1','first_hit' if exterior else 'none'],check=True)
            actual=np.load(p/'output.npz')
            for key,expected in [('points',points),('faces',ids)]:
                got=actual[key]
                assert expected.dtype==got.dtype and expected.shape==got.shape and expected.tobytes()==got.tobytes(),(str(data['names'][i]),key,np.max(abs(expected-got)))
            count+=1
    print(json.dumps(dict(exact=True,cases=count,production_meshes=True)))
