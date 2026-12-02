"""Cold/warm shared-beta transfer, including serialized surface-binding parity."""
import json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
binary,scripts,model,slots,name=sys.argv[1:6]
mode=sys.argv[6] if len(sys.argv)>6 else "normal"
sys.path.insert(0,scripts)
import smpl_surface_retarget_common as c
import shared_smplx_correspondence as s
shared,center,_=c.load_slot_data(Path(slots),name,'target_points')
m=c.build_smplx_model(Path(model),'neutral',1)
v,j=c.zero_pose_vertices_and_joints(m,betas=np.linspace(-.3,.4,10,dtype=np.float32))
v,_,_=c.center_smplx_template(v,j,center);faces=np.asarray(m.faces,np.int32)
with tempfile.TemporaryDirectory() as t:
 p=Path(t);binding=p/('binding' if mode=='suffix' else 'binding.npz');published=Path(str(binding)+'.npz') if mode=='suffix' else binding;config={'correspondence':{'reuse_across_smplx_betas':True,'shared_smplx_template':{'name':name,'gender':'neutral','betas':[0]*10,'surface_binding':str(binding)}}}
 (p/'config.json').write_text(json.dumps(config));np.savez(p/'input.npz',vertices=v,faces=faces)
 if mode=="mismatch_scalar":np.savez(binding,template_name="other",face_ids=np.array(0),bary=np.zeros((len(shared),3),np.float32))
 expected=s.transfer_slots(config=config,slots_path=Path(slots),slots_field='target_points',slot_name=name,motion_template_vertices_centered=v,motion_template_faces=faces,center_mode=center,source_model_type='smplx',smplx_model_dir=Path(model),nearest_vertex_k=24)
 shutil.copy2(published,p/'reference.npz');published.unlink()
 if mode=="mismatch_scalar":np.savez(binding,template_name="other",face_ids=np.array(0),bary=np.zeros((len(shared),3),np.float32))
 for warm in [False,True]:
  before=published.stat().st_mtime_ns if warm else None
  subprocess.run([binary,str(p/'config.json'),slots,name,center,model,str(p/'input.npz'),str(p/'output.npz')],check=True)
  actual=np.load(p/'output.npz')['points'];assert actual.dtype==expected.dtype and actual.shape==expected.shape and actual.tobytes()==expected.tobytes(),('transfer',warm,np.max(abs(actual-expected)))
  with np.load(published) as a,np.load(p/'reference.npz') as b:
   assert a.files==b.files
   for k in a.files:assert a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and a[k].tobytes()==b[k].tobytes(),k
  if warm:assert (before==published.stat().st_mtime_ns)==(mode!="suffix")
  if mode=="suffix":assert not binding.exists()
print(json.dumps(dict(exact=True,mode=mode,cold_warm=2,binding_fields=5,slots=len(shared))))
