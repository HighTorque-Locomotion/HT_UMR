"""Profiling must preserve QP arrays exactly and report nested stage counts."""
import argparse,json,os,subprocess,tempfile
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('binary',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
rng=np.random.default_rng(926);reports=[]
with tempfile.TemporaryDirectory(prefix='umr-qp-profile-') as tmp:
 d=Path(tmp)
 # Explicit legacy eligibility boundary includes soft slacks, not just robot DOFs.
 for n,soft,legacy in [(3,False,False),(3,True,False),(33,True,True),(34,True,True)]:
  inp=d/'input.npz';cfg=d/'config.json'
  np.savez(inp,J=rng.normal(size=(n+4,n)),residual=rng.normal(size=n+4),lower=np.full(n,-.2),upper=np.full(n,.2),ineq_A=rng.normal(size=(2,n)),ineq_b=np.ones(2),soft_costs=np.full(2,2. if soft else 0.))
  cfg.write_text(json.dumps({'damping':.01,'groups':[{'ids':list(range(n)),'radius':.3,'label':'test'}]}))
  outputs=[];profile=None
  for enabled in [False,True]:
   env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');env.pop('UMR_BATCH_PROFILE',None)
   if enabled:env['UMR_BATCH_PROFILE']='1'
   out=d/('profile.npz' if enabled else 'plain.npz');out.unlink(missing_ok=True)
   run=subprocess.run([str(a.binary.resolve()),str(inp),str(cfg),str(out)]+(['--legacy-core'] if legacy else []),env=env,capture_output=True,text=True,check=True)
   lines=[x[len('__UMR_STAGE_PROFILE__'):] for x in run.stdout.splitlines() if x.startswith('__UMR_STAGE_PROFILE__')]
   assert len(lines)==int(enabled),(enabled,run.stdout)
   if enabled:profile=json.loads(lines[0])
   with np.load(out) as archive:outputs.append({k:archive[k] for k in archive.files})
  assert outputs[0].keys()==outputs[1].keys()
  for k,x in outputs[0].items():
   y=outputs[1][k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(n,soft,legacy,k)
  core=legacy and n+(2 if soft else 0)<=35
  expected={'qp_step_total','qp_assembly'}|({'qp_legacy_core'} if core else {'qp_solver_initialize','qp_solver_solve'})
  stages=profile['stages'];assert set(stages)==expected,stages
  assert profile['status']=='ok' and all(v['calls']==1 and v['seconds']>=0 for v in stages.values()),profile
  # All child stages are disjoint, and all are nested within qp_step_total.
  total=stages['qp_step_total']['seconds'];children=sum(v['seconds'] for k,v in stages.items() if k!='qp_step_total')
  assert children<=total<=profile['call_seconds'],profile
  reports.append({'variables':n,'soft_slacks':2 if soft else 0,'legacy_requested':legacy,'exact':True,'profile':profile})
report={'cases':reports,'scope':'Identical input and binary with profiling off/on; all11matrix/cone/dq arrays byte-identical; stage calls and nested durations checked.'}
if a.out:a.out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'exact':True,'cases':len(reports)}))
