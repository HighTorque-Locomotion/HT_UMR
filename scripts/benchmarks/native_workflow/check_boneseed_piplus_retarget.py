"""Offline complete 37-frame BONES-SEED/PiPlus prepared retarget parity; not a speed benchmark."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
for key in ('binary','root','config','prepared','assets','wrap','runtime_share','work'):
    p.add_argument('--'+key.replace('_','-'),required=True)
p.add_argument('--expect-joint-names', choices=('present','none'), default='present')
a=p.parse_args();w=Path(a.work);w.mkdir(parents=True,exist_ok=False)
cfg=json.loads(Path(a.config).read_text());result=w/'result.npz';cfg['retarget']['out']=str(result)
cf=w/'config.json';cf.write_text(json.dumps(cfg,indent=2))
env=dict(os.environ,UMR_SOMA_ASSETS_PATH=a.assets,UMR_SOMA_SMPLX_ASSETS_PATH=a.wrap,UMR_SOMA_DEVICE='cpu',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',UMR_WARP_ROOT=str(Path(a.runtime_share)/'warp'),UMR_WARP_SOURCES=str(Path(a.runtime_share)/'soma_warp'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
report=dict(scope='complete existing 37-frame fixture, genuine trained A021/PiPlus slots, CPU source, no timing claim',accepted=False,commands=[],provenance={})
for path in [a.binary,a.config,str(cf),str(Path(a.prepared)/'regions.npz'),str(Path(a.prepared)/'constrained_slots.npz'),str(Path(a.root)/'scripts/local_regions/retarget.py'),cfg['motion']['data']]:report['provenance'][path]=sha(path)
def save():(w/'report.json').write_text(json.dumps(report,indent=2))
save()
for kind in ('reference','native'):
    result.unlink(missing_ok=True)
    audit=w/('audit_'+kind)
    cmd=([sys.executable,str(Path(a.root)/'scripts/local_regions/retarget.py'),'--config',str(cf),'--prepared',a.prepared,'--audit-dir',str(audit),'--backend','native'] if kind=='reference' else [a.binary,'retarget','--root',a.root,'--config',str(cf),'--local-region-prepared',a.prepared,'--local-region-audit-dir',str(audit)])
    started=time.monotonic();print(kind,flush=True)
    with (w/(kind+'.log')).open('w') as log:r=subprocess.run(cmd,env=env,cwd=a.root,stdout=log,stderr=subprocess.STDOUT)
    report['commands'].append(dict(kind=kind,argv=cmd,returncode=r.returncode,seconds=time.monotonic()-started));save()
    if r.returncode or not result.is_file():raise RuntimeError(kind+' failed')
    shutil.copy2(result,w/(kind+'.npz'))
def compare(x,y):
    fields={}
    with np.load(x,allow_pickle=True) as aa,np.load(y,allow_pickle=True) as bb:
        assert aa.files==bb.files,(x,aa.files,bb.files)
        for key in aa.files:
            u,v=aa[key],bb[key]
            same=u.dtype==v.dtype and u.shape==v.shape and (np.array_equal(u,v) if u.dtype.hasobject else u.tobytes()==v.tobytes())
            fields[key]=dict(exact=bool(same),shape=list(u.shape),dtype=u.dtype.str)
            if not same and u.shape==v.shape and u.dtype.kind in 'fi':fields[key]['max_abs']=float(np.max(np.abs(u-v)))
    return fields
report['output']=compare(w/'reference.npz',w/'native.npz')
report['mapping']=compare(w/'audit_reference/mapping.npz',w/'audit_native/mapping.npz')
report['joint_name_contract'] = {}
for kind in ('reference', 'native'):
    with np.load(w/('audit_'+kind)/'mapping.npz',allow_pickle=True) as values:
        names=values['source_joint_names']
        valid=(names.dtype.kind=='U' and names.ndim==1 and len(names)>0) if a.expect_joint_names=='present' else (names.dtype.kind=='O' and names.shape==() and names.item() is None)
        report['joint_name_contract'][kind]=dict(valid=bool(valid),shape=list(names.shape),dtype=names.dtype.str)
report['retarget_outputs_exact']=all(v['exact'] for v in report['output'].values())
report['audit_metadata_exact']=all(v['exact'] for v in report['mapping'].values())
report['audits']={name:json.loads((w/'audit_reference'/name).read_text())==json.loads((w/'audit_native'/name).read_text()) for name in ('mapping.json','source_binding_audit.json')}
report['dependencies_unchanged']=all(sha(path)==h for path,h in report['provenance'].items())
report['accepted']=all(v['exact'] for group in ('output','mapping') for v in report[group].values()) and all(report['audits'].values()) and report['dependencies_unchanged'] and all(v['valid'] for v in report['joint_name_contract'].values())
report['frames']=report['output']['qpos']['shape'][0]
save();print(json.dumps(dict(accepted=report['accepted'],frames=report['frames'],work=str(w))),flush=True)
if not report['accepted']:raise RuntimeError('retarget parity failed')
