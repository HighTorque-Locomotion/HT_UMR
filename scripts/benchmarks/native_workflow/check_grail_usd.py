import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np,trimesh
from pxr import Usd,UsdGeom,Gf,Sdf,Vt
sys.path.insert(0,sys.argv[2]+'/scripts')
from humanoid_retarget_pipeline_hsi_hoi import export_grail_usd_obj
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for case in range(6):
  usd=p/('scene.usda' if case%2==0 else 'scene.usdc')
  stage=Usd.Stage.CreateNew(str(usd));root=UsdGeom.Xform.Define(stage,'/Root')
  root.AddTranslateOp().Set(Gf.Vec3d(1.123,-.7,2.3))
  root.AddRotateXYZOp().Set(Gf.Vec3f(12.,-8.,30.))
  for part in range(2 if case>=4 else 1):
   prim=UsdGeom.Mesh.Define(stage,f'/Root/mesh{part}');box=trimesh.creation.box(extents=[.3,.7,1.1]);vertices=np.asarray(box.vertices,np.float32);faces=np.asarray(box.faces,np.int32)
   if case in (2,3):faces[::2]=np.fliplr(faces[::2])
   if case==5:faces=np.fliplr(faces)
   prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices));prim.CreateFaceVertexCountsAttr([3]*len(faces));prim.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
   prim.AddTranslateOp().Set(Gf.Vec3d(part*.37,part*.2,-.1))
   if case not in (1,2,4,5):
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex)
   if case in (1,2,4,5):
    facevarying=case in (2,5);uv=np.arange((len(faces)*3 if facevarying else len(vertices))*2,dtype=np.float32).reshape(-1,2)*.013
    st=UsdGeom.PrimvarsAPI(prim).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying if facevarying else UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(uv))
    if facevarying:st.SetIndices(np.arange(len(uv)-1,-1,-1).tolist())
  stage.GetRootLayer().Save();stage=None
  scale=np.array([1.3,.7,.01])
  obj=p/'object.obj';export_grail_usd_obj(usd,obj,None,scale)
  expected=obj.read_bytes();mtl=obj.with_suffix('.mtl').read_bytes()
  subprocess.run([sys.argv[1],str(usd),str(obj),*[str(v) for v in scale]],check=True)
  assert obj.read_bytes()==expected,(case,obj.read_text(),expected.decode())
  assert obj.with_suffix('.mtl').read_bytes()==mtl
  print(json.dumps(dict(exact=True,case=case,binary_usd=case%2==1)),flush=True)

 # Preserve the original missing-primvar failure instead of supplying defaults.
 usd=p/'missing_st.usda';stage=Usd.Stage.CreateNew(str(usd));prim=UsdGeom.Mesh.Define(stage,'/Object')
 prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(box.vertices,np.float32)));prim.CreateFaceVertexCountsAttr([3]*len(box.faces));prim.CreateFaceVertexIndicesAttr(box.faces.reshape(-1).tolist());stage.GetRootLayer().Save();stage=None
 try:export_grail_usd_obj(usd,p/'invalid.obj',None,np.ones(3))
 except RuntimeError:pass
 else:raise AssertionError('reference accepted missing st')
 result=subprocess.run([sys.argv[1],str(usd),str(p/'invalid.obj'),'1','1','1'],capture_output=True,text=True)
 assert result.returncode!=0 and 'invalid attribute' in result.stderr,result
 print(json.dumps(dict(missing_st_rejected=True)),flush=True)
