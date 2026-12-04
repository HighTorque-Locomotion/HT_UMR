"""Full existing SMPL-X PiPlus motion regression, including the no-joint-names audit contract."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for key in ('binary','root','config','prepared','reference','work'):p.add_argument('--'+key,required=True)
a=p.parse_args();w=Path(a.work);w.mkdir(parents=True,exist_ok=False);ref=Path(a.reference)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
report={'accepted':False,'scope':'complete existing 5771-frame SMPL-X PiPlus motion, frozen Python oracle, original CUDA source batch60','provenance':{p:sha(p) for p in (a.binary,a.config,str(Path(a.prepared)/'regions.npz'),str(Path(a.prepared)/'constrained_slots.npz'),str(ref/'result.npz'))}}
cmd=[a.binary,'retarget','--root',a.root,'--config',a.config,'--local-region-prepared',a.prepared,'--local-region-audit-dir',str(w/'audit'),'--out',str(w/'result.npz')]
report['command']=cmd
(w/'report.json').write_text(json.dumps(report,indent=2))
started=time.monotonic()
with (w/'native.log').open('w') as log:r=subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,cwd=a.root)
report.update(returncode=r.returncode,diagnostic_seconds=time.monotonic()-started)
(w/'report.json').write_text(json.dumps(report,indent=2))
if r.returncode:raise RuntimeError('native failed')
def compare(x,y):
 with np.load(x,allow_pickle=True) as aa,np.load(y,allow_pickle=True) as bb:
  assert aa.files==bb.files,(aa.files,bb.files)
  fields={}
  for key in aa.files:
   u,v=aa[key],bb[key];same=u.dtype==v.dtype and u.shape==v.shape and (np.array_equal(u,v) if u.dtype.hasobject else u.tobytes()==v.tobytes());fields[key]={'exact':bool(same),'shape':list(u.shape),'dtype':u.dtype.str}
   if not same and u.shape==v.shape and u.dtype.kind in 'fi':fields[key]['max_abs']=float(np.max(np.abs(u-v)))
 return fields
report['output']=compare(ref/'result.npz',w/'result.npz');report['mapping']=compare(ref/'audit/mapping.npz',w/'audit/mapping.npz')
report['audit_json']={f:json.loads((ref/'audit'/f).read_text())==json.loads((w/'audit'/f).read_text()) for f in ('mapping.json','source_binding_audit.json')}
with np.load(w/'audit/mapping.npz',allow_pickle=True) as z:
 names=z['source_joint_names'];report['none_contract']=names.dtype.kind=='O' and names.shape==() and names.item() is None
report['dependencies_unchanged']=all(sha(p)==v for p,v in report['provenance'].items())
report['accepted']=report['none_contract'] and report['dependencies_unchanged'] and all(report['audit_json'].values()) and all(v['exact'] for group in ('output','mapping') for v in report[group].values())
(w/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({'accepted':report['accepted'],'frames':report['output']['qpos']['shape'][0]}),flush=True)
if not report['accepted']:raise RuntimeError('parity failed')
