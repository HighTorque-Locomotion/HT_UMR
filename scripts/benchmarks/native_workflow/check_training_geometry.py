import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2])
import train_correspondence_template_residual_ae as train
rng=np.random.default_rng(371);count=0
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    for n in [1,7,8,31,128,129,512,4096]:
        for mode in ['none','mean_radius','per_sample_height']:
            if n==1 and mode=='per_sample_height':continue
            points=rng.normal(size=(2,n,3)).astype(np.float32)
            if n==31:points=np.round(points)
            np.savez(p/'input.npz',points=points)
            normalized,centers,scales=train.compute_normalization(points,mode)
            for sort in ['none','y_z_x','z_y_x']:
                order=train.sort_template_points(normalized[0],sort)
                edges=train.build_template_knn_edges(normalized[0,order],8)
                subprocess.run([sys.argv[1],str(p/'input.npz'),str(p/'output.npz'),mode,sort,'8'],check=True)
                actual=np.load(p/'output.npz')
                for key,value in dict(points=normalized,centers=centers,scales=scales,order=order,edges=edges).items():assert value.dtype==actual[key].dtype and value.shape==actual[key].shape and value.tobytes()==actual[key].tobytes(),(n,mode,sort,key,np.max(np.abs(value-actual[key])))
                count+=1
print(json.dumps(dict(exact=True,cases=count)))
# Disconnected meshes, repeated faces, tied distances and chunk boundaries.
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    for n in [2,7,129,513]:
        for disconnected in [False,True]:
            vertices=rng.normal(size=(21,3)).astype(np.float32)
            faces=np.array([[i,i+1,i+2] for i in range(19) if not disconnected or i not in [8,9]],np.int32)
            faces=np.concatenate([faces,faces[:3]])
            ids=rng.integers(0,len(faces),n,dtype=np.int32)
            points=vertices[faces[ids]].mean(axis=1).astype(np.float32)
            np.savez(p/'input.npz',points=points[None],vertices=vertices,faces=faces,sample_faces=ids)
            expected=train.build_template_geodesic_edges(points,vertices,faces,ids,k=8)
            subprocess.run([sys.argv[1],str(p/'input.npz'),str(p/'output.npz'),'geodesic','none','8'],check=True)
            actual=np.load(p/'output.npz')['edges']
            assert expected.dtype==actual.dtype and expected.shape==actual.shape and expected.tobytes()==actual.tobytes(),(n,disconnected,'geodesic')
            count+=1
print(json.dumps(dict(exact=True,cases=count)))
