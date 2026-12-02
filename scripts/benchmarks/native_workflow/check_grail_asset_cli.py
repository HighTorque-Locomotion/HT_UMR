"""Offline reference for standalone native GRAIL multi-process conversion."""
import json, shutil, subprocess, sys
from pathlib import Path
import mujoco
binary,repo,fixture,directory=sys.argv[1:]
p=Path(directory);p.mkdir(parents=True,exist_ok=False)
for workers in (1,2,4):
 root=p/str(workers);shutil.copytree(Path(fixture)/'recon',root/'recon');shutil.copytree(Path(fixture)/'object_usd',root/'object_usd')
 for name in ('actor_b','actor_c'):
  shutil.copy2(root/'recon'/'actor.pkl',root/'recon'/(name+'.pkl'));shutil.copy2(root/'object_usd'/'actor.usd',root/'object_usd'/(name+'.usd'))
 args=['--data-root',str(root),'--workers',str(workers),'--progress-every','1']
 subprocess.run([sys.executable,str(Path(repo)/'scripts/prepare_grail_object_mjcf.py')]+args,check=True)
 shutil.copytree(root/'object_mjcf',root/'reference');shutil.rmtree(root/'object_mjcf')
 subprocess.run([binary,'prepare-grail-objects','--root',repo]+args,check=True)
 for expected in (root/'reference').rglob('*'):
  if not expected.is_file():continue
  actual=root/'object_mjcf'/expected.relative_to(root/'reference')
  if expected.suffix=='.json':assert json.loads(expected.read_text())==json.loads(actual.read_text()),expected
  elif expected.suffix!='.xml':assert expected.read_bytes()==actual.read_bytes(),expected
 for name in ('actor','actor_b','actor_c'):
  a=mujoco.MjModel.from_xml_path(str(root/'reference'/name/'grail_object.xml'));b=mujoco.MjModel.from_xml_path(str(root/'object_mjcf'/name/'grail_object.xml'))
  for field in ('qpos0','body_mass','body_inertia','geom_pos','geom_quat','geom_size','mesh_vert','mesh_face'):
   assert getattr(a,field).tobytes()==getattr(b,field).tobytes(),field
 times={str(f):f.stat().st_mtime_ns for f in (root/'object_mjcf').glob('actor*/*')}
 subprocess.run([binary,'prepare-grail-objects','--root',repo]+args,check=True)
 assert times=={str(f):f.stat().st_mtime_ns for f in (root/'object_mjcf').glob('actor*/*')}
 print(json.dumps(dict(workers=workers,trajectories=3,exact=True,reuse=True)),flush=True)
