import os,sys,json,tempfile,subprocess,shutil
from pathlib import Path
import numpy as np,trimesh,mujoco
binary,repo,work=sys.argv[1:];p=Path(work);p.mkdir(exist_ok=False,parents=True)
for case in range(3):
 root=p/str(case);meshes=root/'object_meshes';meshes.mkdir(parents=True);seq=root/'actor';seq.mkdir()
 mesh=trimesh.creation.box() if case!=1 else trimesh.creation.icosphere(subdivisions=1)
 if case==1:mesh.vertices[mesh.vertices[:,2]>0,0]*=.3
 stem='Ächair😀' if case==2 else 'chair';obj=meshes/(stem+'.obj');obj.write_text(trimesh.exchange.obj.export_obj(mesh,include_normals=False,include_color=False))
 (seq/'metadata.json').write_text(json.dumps(dict(dataset='hiphi',objects=[dict(object_id=stem,mesh_id=stem)])))
 item=dict(name=stem,mesh_id=stem,obj=str(obj),xml=str(obj.with_suffix('.xml')),prop=str(seq/'object_tracks/chair.csv'));itempath=root/'item.json';itempath.write_text(json.dumps(item))
 subprocess.run([sys.executable,str(Path(repo)/'scripts/prepare_hiphi_object_mjcf.py'),'--data',str(seq)],check=True)
 directory=meshes/'object_collision'/stem;reference=root/'reference';shutil.copytree(directory,reference);original=mujoco.MjModel.from_xml_path(str(obj.with_suffix('.xml')))
 shutil.rmtree(directory);obj.with_suffix('.xml').unlink()
 subprocess.run([binary,str(itempath)],check=True)
 assert json.loads((directory/'metadata.json').read_text())==json.loads((reference/'metadata.json').read_text())
 assert (directory/'method.txt').read_text()==(reference/'method.txt').read_text()
 for file in reference.glob('collision_*.obj'):
  a=trimesh.load(file,force='mesh',process=False);b=trimesh.load(directory/file.name,force='mesh',process=False)
  for k in ('vertices','faces'):
   x,y=np.asarray(getattr(a,k)),np.asarray(getattr(b,k));assert x.shape==y.shape and x.tobytes()==y.tobytes(),(case,file.name,k)
 actual=mujoco.MjModel.from_xml_path(str(obj.with_suffix('.xml')))
 assert original.names==actual.names
 for field in ('qpos0','body_pos','body_quat','body_mass','body_inertia','geom_pos','geom_quat','geom_size','geom_type','geom_group','geom_contype','geom_conaffinity','mesh_vert','mesh_face'):
  a,b=getattr(original,field),getattr(actual,field);assert a.shape==b.shape and a.tobytes()==b.tobytes(),(case,field)
 times={str(f):f.stat().st_mtime_ns for f in directory.iterdir()}
 subprocess.run([binary,str(itempath)],check=True)
 assert times=={str(f):f.stat().st_mtime_ns for f in directory.iterdir()}
 print(json.dumps(dict(exact=True,case=case,parts=len(list(reference.glob('collision_*.obj'))),warm_reuse=True)),flush=True)
