import sys,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2])
import build_correspondence_ae_dataset as build
root=Path(sys.argv[4]);root.mkdir(exist_ok=True)
data=np.load(sys.argv[3]);original=build.exterior_surface_mask

def capture(vertices,faces,points,normals,ids,**kwargs):
    mask=original(vertices,faces,points,normals,ids,**kwargs)
    repeated=original(vertices,faces,points,normals,ids,**kwargs)
    print('oracle repeat',np.count_nonzero(mask!=repeated),flush=True)
    np.savez(root/'input.npz',vertices=vertices,faces=faces,points=points,normals=normals,ids=ids)
    np.savez(root/'oracle.npz',mask=mask)
    subprocess.run([sys.argv[1],str(root/'input.npz'),str(root/'native.npz')],check=True)
    got=np.load(root/'native.npz')['mask'];bad=np.flatnonzero(got!=mask)
    print('mismatches',len(bad),'face ids',np.unique(ids[bad]).tolist(),flush=True)
    assert np.array_equal(got,mask)
    return mask
build.exterior_surface_mask=capture
build.sample_surface(data['mesh_vertices_1'],data['mesh_faces_1'],256,71,oversample_ratio=8,exterior_only=True,exterior_method='first_hit')
