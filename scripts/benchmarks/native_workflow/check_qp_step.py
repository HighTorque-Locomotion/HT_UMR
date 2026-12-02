"""Whole QP-step assembly/solve comparison against the unchanged Python function."""
from pathlib import Path
import json, subprocess,sys,tempfile
import numpy as np
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
import clarabel
rng=np.random.default_rng(926)
legacy = sys.argv[3] if len(sys.argv)>3 else "native"
if legacy != "native":
 from legacy_oracle import prepare
 prepare(Path(sys.argv[2]).parent)
 from umr_acceleration.conic import install
 install(common)
if legacy == "cpp_core":
 from umr_acceleration.solver_core import install, get_solver
 install(common)
 original=get_solver
else:
 original=clarabel.DefaultSolver
captured={}
def capture(P,q,A,b,cones,settings):
 captured.update(P=P.copy(),q=q.copy(),A=A.copy(),b=b.copy(),cones=cones)
 return original(P,q,A,b,cones,settings)
if legacy == "cpp_core":common._engineering_solver_core_get=capture
else:clarabel.DefaultSolver=capture
count=0
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 for n in [1,3,33,34,35,36]:
  for mode in range(4):
   J=rng.normal(size=(n*3+2,n));r=rng.normal(size=len(J));lo=np.full(n,-0.5);up=np.full(n,0.5)
   a=rng.normal(size=(4,n));b=np.ones(4)*0.4;soft=np.array([0.,1.,3.,0.]) if mode&1 else np.zeros(4)
   groups=[(np.arange(n,dtype=np.int32),0.4,'local')] if mode&2 else []
   dq=common.solve_clarabel_qp_step(J,r,1e-3,lo,up,ineq_A=a,ineq_b=b,ineq_soft_costs=soft,l2_step_limits=groups)
   src=root/'input.npz';out=root/'output.npz';config=root/'config.json'
   np.savez(src,J=J,residual=r,lower=lo,upper=up,ineq_A=a,ineq_b=b,soft_costs=soft)
   config.write_text(json.dumps(dict(damping=1e-3,groups=[dict(ids=ids.tolist(),radius=radius,label=label) for ids,radius,label in groups])))
   run=subprocess.run([sys.argv[1],str(src),str(config),str(out)]+(["--legacy-core"] if legacy=="cpp_core" else []),capture_output=True,text=True)
   assert run.returncode==0,run.stderr
   actual=np.load(out)
   expected={'q':captured['q'],'b':captured['b'],'dq':dq}
   for name in ['P','A']:
    matrix=captured[name]
    expected.update({name+'_values':matrix.data,name+'_colptr':matrix.indptr.astype(np.uint64),name+'_rows':matrix.indices.astype(np.uint64)})
   expected['cone_dims']=np.array([c.dim for c in captured['cones']],dtype=np.uint64)
   expected['cone_types']=np.array([1 if isinstance(c,clarabel.NonnegativeConeT) else 2 for c in captured['cones']],dtype=np.uint32)
   for name,value in expected.items():
    assert value.shape==actual[name].shape and value.dtype==actual[name].dtype,name
    assert value.tobytes()==actual[name].tobytes(),(n,mode,name,float(np.max(np.abs(value-actual[name]))) if value.size else 0)
   count+=1
print(json.dumps(dict(exact=True,cases=count,backend=legacy,scope='complete QP step, including matrices/cones and clipped dq')))
