"""Offline observer around the original streaming/batch worker, preserving GC."""
import ast,sys,time,os
from pathlib import Path
clean='--clean' in sys.argv[2:]
if clean:os.environ.pop('UMR_BATCH_PROFILE',None)
root=Path(sys.argv[1]);sys.path[:0]=[str(root/'scripts'),str(root)]
import retarget_smpl_to_humanoid_surface_vector_batch as rt
from batch_cpu_worker import serve
if not clean:
 tree=ast.parse(Path(rt.__file__).read_text())
 main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
 body=[];starts=ends=0
 for n in main.body:
  if isinstance(n,ast.With) and any(isinstance(x.context_expr,ast.Call) and isinstance(x.context_expr.func,ast.Name) and x.context_expr.func.id=='tqdm' for x in n.items):
   body.append(ast.parse('__bench_start=__bench_clock()').body[0]);starts+=1
  if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='unfiltered_qpos_seq':
   body.append(ast.parse("print('__UMR_TRAJECTORY_SECONDS__'+str(__bench_clock()-__bench_start),flush=True)").body[0]);ends+=1
  body.append(n)
 assert (starts,ends)==(1,1),(starts,ends)
 main.body=body;rt.__dict__['__bench_clock']=time.perf_counter
 exec(compile(ast.fix_missing_locations(ast.Module(body=[main],type_ignores=[])),rt.__file__,'exec'),rt.__dict__)
print('__UMR_BENCH_READY__',flush=True)
serve(rt.main)
