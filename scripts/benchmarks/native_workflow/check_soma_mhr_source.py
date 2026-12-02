"""Strict full BONES-SEED source wrapper oracle (no upstream diagnostic injection)."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
binary, repo, assets, motion, lod, batch, fingers = sys.argv[1:]
sys.path.insert(0, str(Path(repo) / 'scripts'))
from soma_source import load_soma_bvh_motion, boneseed_template_vertices_joints_faces, soma_motion_vertices_joints
rng = np.random.default_rng(112)
with tempfile.TemporaryDirectory() as temp:
    p = Path(temp)
    pose = np.zeros(136, dtype=np.float32)
    pose[130:136] = rng.normal(size=6).astype(np.float32) * .01
    np.savez(p/'shape.npz', identity_params=rng.normal(size=45).astype(np.float32)*.1,
             scale_params=rng.normal(size=68).astype(np.float32)*.01, pose_params=pose)
    seq = load_soma_bvh_motion(motion)
    seq.update(soma_shape_params_path=str(p/'shape.npz'), soma_assets_path=assets,
               soma_lod=lod, soma_device='cpu', source_format='boneseed_bvh')
    v, j, f, meta = boneseed_template_vertices_joints_faces(seq)
    mv, mj, mf = soma_motion_vertices_joints(seq, np.arange(seq['num_frames']), batch_size=int(batch), zero_fingers=bool(int(fingers)))
    subprocess.run([binary, motion, str(p/'shape.npz'), assets, lod, 'cpu', batch, fingers, str(p/'out.npz')], check=True)
    with np.load(p/'out.npz') as actual:
        expected = dict(template_points=v, template_joints=j, template_faces=f, vertices=mv, joints=mj, faces=mf)
        for key,x in expected.items():
            y = actual['template_t_pose_world'][:,:3,3] if key=='template_joints' else actual[key]
            assert x.shape == y.shape and x.dtype == y.dtype and x.tobytes()==y.tobytes(), (key,x.shape,y.shape,str(x.dtype),str(y.dtype),float(np.max(abs(x-y))),int(np.count_nonzero(x!=y)))
    print(json.dumps(dict(exact=True,device='cpu',lod=lod,frames=seq['num_frames'],batch_size=int(batch),zero_fingers=bool(int(fingers)),fields=len(expected))))
