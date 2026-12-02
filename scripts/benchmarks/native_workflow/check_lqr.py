import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
rng=np.random.default_rng(981);count=0;original=common.sparse_linalg.spsolve
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);(p/'model.xml').write_text('<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1"/><body><joint type="hinge" range="-60 60"/><geom type="sphere" size=".1"/></body></body></worldbody></mujoco>');model=mujoco.MjModel.from_xml_path(str(p/'model.xml'))
 for n in [1,2,5,128,3945]:
  for mode in range(5):
   q=rng.normal(size=(n,model.nq));q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1,keepdims=True);columns=np.array([7],np.int32);params=[1.,.2 if mode==0 else 0.,.1,.01,float(mode!=1),1 if mode&1 else 0,1 if mode&2 else 0];captured={}
   def capture(A,b):
    captured.update(values=A.data.copy(),rows=A.indices.copy(),colptr=A.indptr.copy(),rhs=b.flatten(order='F'));return original(A,b)
   common.sparse_linalg.spsolve=capture
   expected=common.lqr_smooth_qpos_sequence(model,q,columns,data_cost=params[0],velocity_cost=params[1],acceleration_cost=params[2],jerk_cost=params[3],include_root_translation=bool(params[4]),anchor_start_frames=int(params[5]),anchor_end_frames=int(params[6]))
   common.sparse_linalg.spsolve=original;np.savez(p/'in.npz',qpos=q,columns=columns,params=np.array(params));subprocess.run([sys.argv[1],str(p/'model.xml'),str(p/'in.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    for key,value in dict(qpos=expected,**captured).items():assert value.shape==actual[key].shape and value.tobytes()==actual[key].tobytes(),(n,mode,key,np.max(np.abs(value-actual[key])))
   count+=1
print(json.dumps(dict(exact=True,cases=count)))
