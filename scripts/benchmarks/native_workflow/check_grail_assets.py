import os,sys,json,subprocess,shutil
from pathlib import Path
import numpy as np,trimesh,joblib,mujoco
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,Gf,Sdf,Vt
sys.path.insert(0,sys.argv[2]+'/scripts')
import humanoid_retarget_pipeline_hsi_hoi as reference
binary,repo,work=sys.argv[1:];p=Path(work);p.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(631)
for case in range(4):
 root=p/str(case);(root/'recon').mkdir(parents=True);(root/'object_usd').mkdir();recon=root/'recon'/'actor.pkl'
 mesh=trimesh.creation.box(extents=[.5,.3,.8]) if case!=2 else trimesh.creation.icosphere(subdivisions=1)
 if case==2:mesh.vertices[mesh.vertices[:,2]>0,0]*=.3
 usd=root/'object_usd'/'actor.usd';stage=Usd.Stage.CreateNew(str(usd));prim=UsdGeom.Mesh.Define(stage,'/Object');prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices,np.float32)));prim.CreateFaceVertexCountsAttr([3]*len(mesh.faces));prim.CreateFaceVertexIndicesAttr(mesh.faces.reshape(-1).tolist());UsdGeom.PrimvarsAPI(prim).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex);stage.GetRootLayer().Save();stage=None
 joblib.dump(dict(obj_data=dict(obj_t=rng.normal(size=(37,3)),obj_R=Rotation.random(37,random_state=rng).as_matrix().astype(np.float32),obj_scale=np.array([1.3,.7,.01]))),recon,compress=3)
 if case==3:
  from PIL import Image
  textures=root/'object_usd'/'textures'/'actor';textures.mkdir(parents=True)
  Image.new('RGB',(4,4),(127,63,231)).save(textures/'albedo.PNG')
 config=dict(hsi_hoi=dict(object={}));workdir=root/'work'
 if case:config['hsi_hoi']['object']['grail_mjcf_dir']='auto'
 config_file=root/'config.json';config_file.write_text(json.dumps(config))
 expected_dir=reference.prepare_grail_object_assets('actor',recon,config,False,False,workdir)
 backup=root/'backup';shutil.copytree(expected_dir,backup);original=mujoco.MjModel.from_xml_path(str(expected_dir/'grail_object.xml'))
 output_root=root/'object_mjcf' if case else workdir/'grail_objects'
 if case:shutil.copy2(output_root/'manifest.json',root/'reference_manifest.json')
 shutil.rmtree(output_root)
 subprocess.run([binary,str(recon),str(config_file),str(workdir),repo],check=True)
 for file in backup.iterdir():
  target=expected_dir/file.name
  if file.suffix=='.json':assert json.loads(file.read_text())==json.loads(target.read_text()),(case,file.name)
  elif file.suffix!='.xml':assert file.read_bytes()==target.read_bytes(),(case,file.name)
 if case:assert json.loads((output_root/'manifest.json').read_text())==json.loads((root/'reference_manifest.json').read_text())
 actual=mujoco.MjModel.from_xml_path(str(expected_dir/'grail_object.xml'))
 for field in ('qpos0','body_mass','body_inertia','geom_pos','geom_quat','geom_size','mesh_vert','mesh_face'):
  a,b=getattr(original,field),getattr(actual,field);assert a.shape==b.shape and a.tobytes()==b.tobytes(),(case,field)
 times={str(f):f.stat().st_mtime_ns for f in expected_dir.iterdir()}
 subprocess.run([binary,str(recon),str(config_file),str(workdir),repo],check=True)
 assert times=={str(f):f.stat().st_mtime_ns for f in expected_dir.iterdir()}
 print(json.dumps(dict(exact=True,case=case,warm_reuse=True)),flush=True)
