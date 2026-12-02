"""Stage names/call counts/status parity; timing values are intentionally measured."""
import json,os,subprocess,sys,tempfile,shutil,math
from pathlib import Path
binary,scripts,fixture=sys.argv[1:];fixture=Path(fixture);root=Path(scripts).parent
base=json.loads(subprocess.check_output([binary,'inspect-pipeline','--root',str(root),'--config',str(fixture/'config.json')]))['retarget_argv'];base[base.index('--stream-chunk-frames')+1]='5'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',UMR_BATCH_PROFILE='1')
def run(command):
 p=subprocess.run(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 lines=[line for line in p.stdout.splitlines() if line.startswith('__UMR_STAGE_PROFILE__')];assert len(lines)==1,(command,p.stdout[-2000:]);profile=json.loads(lines[0][21:])
 assert math.isfinite(profile['call_seconds']) and profile['call_seconds']>=0
 for value in profile['stages'].values():assert value['seconds']>=0 and math.isfinite(value['seconds'])
 return p.returncode,profile
EXTRA_STAGES={"trajectory_solve_and_selection","qp_step_total","qp_assembly","qp_solver_initialize","qp_solver_solve","qp_legacy_core","source_self_contacts","source_surface_binding_and_rotations"}
reports={}
with tempfile.TemporaryDirectory() as tmp:
 w=Path(tmp);base[base.index('--out')+1]=str(w/'result.npz')
 for mode in ['prepare_npz','prepare_npy','cached','stream','invalid']:
  a=list(base)
  if mode.startswith('prepare'):
   cache=w/('features.npycache' if mode.endswith('npy') else 'features.npz');a+=['--source-feature-cache',str(cache),'--prepare-source-cache-only']
  elif mode=='cached':a+=['--source-feature-cache',str(fixture/'oracle_cache.npz')]
  elif mode=='invalid':a+=['--invalid-option']
  code,expected=run([sys.executable,str(Path(scripts)/'retarget_smpl_to_humanoid_surface_vector_batch.py'),*a])
  if mode=='prepare_npy':shutil.rmtree(cache)
  command='prepare-source-cache' if mode.startswith('prepare') else 'retarget-batch'
  native_code,actual=run([binary,command,'--root',str(root),*a])
  assert code==native_code,(mode,code,native_code)
  assert expected['status']==actual['status'] and expected['note']==actual['note'],mode
  ec={k:v['calls'] for k,v in expected['stages'].items()};ac={k:v['calls'] for k,v in actual['stages'].items()}
  assert set(ec)<=set(ac),(mode,'missing reference stages',set(ec)-set(ac))
  assert all(ac[k]==v for k,v in ec.items()),(mode,ec,ac)
  assert set(ac)-set(ec)<=EXTRA_STAGES,(mode,'unknown extras',set(ac)-set(ec)-EXTRA_STAGES)
  if actual['status']=='ok' and 'qp_step_total' in ac:
   total=ac['qp_step_total'];assembly=ac.get('qp_assembly',0);init=ac.get('qp_solver_initialize',0);solve=ac.get('qp_solver_solve',0);legacy=ac.get('qp_legacy_core',0)
   assert total==assembly and init==solve and total==solve+legacy,(mode,'QP call accounting',ac)
  elif any(k.startswith('qp_') for k in ac):
   assert ac.get('qp_step_total',0)>=ac.get('qp_solver_initialize',0)+ac.get('qp_legacy_core',0)>=ac.get('qp_solver_solve',0),(mode,'failed QP accounting',ac)
  reports[mode]=ac
print(json.dumps(dict(exact=True,scope="Reference stage names/calls/status/note exact; only whitelisted native diagnostics allowed",native_extra_whitelist=sorted(EXTRA_STAGES),stage_calls=reports)))
