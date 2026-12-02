"""Original standalone multi-template dataset command, matched whole NPZ fields."""
import argparse,contextlib,io,json,subprocess,sys
from pathlib import Path
import numpy as np
paths_only='--output-paths-only' in sys.argv[1:]
root,binary,base,out=map(Path,[x for x in sys.argv[1:] if x!='--output-paths-only']);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import build_correspondence_ae_dataset as ref
from humanoid_retarget_config import load_config,robot_config,resolve_path
c=load_config(base);robot=robot_config(c);xml=resolve_path(robot['xml'],c)
models=resolve_path(c.get('smplx_model_dir','smpl'),c)
missing=out/'absent-models'
common=['--smpl-dir',str(missing),'--smplx-dir',str(missing),'--smplh-dir',str(missing),'--no-g1-brainco-hand','--no-pipluspro','--no-supported-robots','--num-points','64','--surface-oversample-ratio','2','--no-robot-exterior-surface']
cases=[('empty',[]),('g1',['--include-original-g1','--g1-xml',str(xml)]),('human_g1',['--smplx-dir',str(models),'--include-original-g1','--g1-xml',str(xml)]),('piplus',['--include-pipluspro']),('mixed',['--include-original-g1','--g1-xml',str(xml),'--include-pipluspro'])]
for name in ref.SUPPORTED_ROBOT_SAMPLE_NAMES:cases.append((name,['--include-supported-robots','--supported-robot-names',name]))
output_names={'out_no_suffix':'foo','out_uppercase_suffix':'foo.NPZ','out_npz_suffix':'foo.npz','out_space_directory':'space directory/output file'}
path_cases=[(name,['--include-original-g1','--g1-xml',str(xml)]) for name in output_names]
cases=path_cases if paths_only else cases+path_cases
reports=[]
for name,extra in cases:
 case=out/name;case.mkdir();requested=case/output_names.get(name,'dataset.npz');target=Path(str(requested)+('.npz' if not str(requested).endswith('.npz') else ''));cli=[*common,*extra,'--out',str(requested)]
 sys.argv=['build',*cli];log=io.StringIO()
 with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
  try:ref.main();error=None
  except Exception as e:error=type(e).__name__;print(repr(e))
 (case/'reference.log').write_text(log.getvalue())
 if name in output_names:assert error is None,(name,'output-path fixture requires successful dataset construction',error)
 if not error:
  assert target.is_file(),(name,'reference output path',target)
  if requested!=target:assert not requested.exists(),(name,'unexpected unsuffixed reference output')
  with np.load(target,allow_pickle=True) as data:expected={k:data[k] for k in data.files}
  target.rename(case/'reference.npz')
 proc=subprocess.run([str(binary),'build-dataset','--root',str(root),*cli],capture_output=True,text=True)
 (case/'native.log').write_text(proc.stdout+proc.stderr)
 if error:assert proc.returncode!=0,(name,error)
 else:
  assert proc.returncode==0,(name,proc.stderr)
  assert target.is_file(),(name,'native output path',target)
  if requested!=target:assert not requested.exists(),(name,'unexpected unsuffixed native output')
  with np.load(target,allow_pickle=True) as data:
   assert data.files==list(expected),(name,'fields')
   for k,x in expected.items():
    y=data[k];assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(name,k,float(np.max(np.abs(x-y))) if x.dtype.kind not in 'UOS' else (x,y))
 reports.append({'fixture':name,'requested_path':str(requested.relative_to(case)),'actual_path':str(target.relative_to(case)),'reference_error':error,'exact' if not error else 'both_rejected':True});print(reports[-1],flush=True)
(out/'report.json').write_text(json.dumps(reports,indent=2)+'\n')
