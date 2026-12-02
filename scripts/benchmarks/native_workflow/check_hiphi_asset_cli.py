"""Offline oracle for the native standalone HiPHI asset command."""
import json, shutil, subprocess, sys
from pathlib import Path
import mujoco, numpy as np, trimesh
binary, repo, directory = sys.argv[1:]
p = Path(directory); p.mkdir(parents=True, exist_ok=False)
source = p / 'sequence'; source.mkdir(); meshes = p / 'object_meshes'; meshes.mkdir()
(source / 'metadata.json').write_text(json.dumps(dict(dataset='hiphi',objects=[dict(object_id='chair',mesh_id='chair'),dict(object_id='box',mesh_id='box')])))
for name in ('chair','box'):
 (meshes / (name+'.obj')).write_text(trimesh.exchange.obj.export_obj(trimesh.creation.box(extents=[30,20,40]),include_normals=False,include_color=False))
base=['--data',str(source)]
for case,extra in enumerate((['--object-id','chair'],['--object-id','box','--mesh-scale','.02','--threshold','.04','--max-convex-hull','12','--mcts-iterations','50','--resolution','1000','--no-validate'])):
 command=base+extra; name=extra[1]
 subprocess.run([sys.executable,str(Path(repo)/'scripts/prepare_hiphi_object_mjcf.py')]+command,check=True)
 expected=json.loads((meshes/'object_collision'/name/'metadata.json').read_text())
 model=mujoco.MjModel.from_xml_path(str(meshes/(name+'.xml')))
 shutil.rmtree(meshes/'object_collision'/name);(meshes/(name+'.xml')).unlink()
 subprocess.run([binary,'prepare-hiphi-object','--root',repo]+command,check=True)
 assert expected==json.loads((meshes/'object_collision'/name/'metadata.json').read_text())
 actual=mujoco.MjModel.from_xml_path(str(meshes/(name+'.xml')))
 for key in ('qpos0','body_mass','body_inertia','geom_pos','geom_quat','geom_size','mesh_vert','mesh_face'):
  a,b=getattr(model,key),getattr(actual,key);assert a.shape==b.shape and a.tobytes()==b.tobytes(),key
 times={str(f):f.stat().st_mtime_ns for f in (meshes/'object_collision'/name).iterdir()}
 subprocess.run([binary,'prepare-hiphi-object','--root',repo]+command,check=True)
 assert times=={str(f):f.stat().st_mtime_ns for f in (meshes/'object_collision'/name).iterdir()}
 print(json.dumps(dict(case=case,exact=True,warm_reuse=True)),flush=True)
for extra in ([],['--object-id','missing'],['--mesh-scale','0'],['--unknown']):
 r=subprocess.run([binary,'prepare-hiphi-object','--root',repo]+base+extra,capture_output=True)
 assert r.returncode!=0,extra
print(json.dumps(dict(invalid_cases=4,rejected=True)),flush=True)
