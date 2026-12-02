"""BONES-SEED deferred discovery/shape inventory oracle, with unreadable BVHs.

Dry correspondence mode must inventory names without parsing BVH or model files.
"""
import json,subprocess,sys,os,re,ast
from pathlib import Path
root,binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
reports=[]
for i,(variant,actors,motions,limit) in enumerate([
 ('uniform',['soma_base_fit_mhr_params'],['walk','dance'],0),
 ('proportional',['A01','A02','A03'],['walk__A01','dance__A02_M'],0),
 ('proportional',['A01','A02'],['walk__A01','dance__A02_M'],1),
 ('proportional',['A01'],['walk__A02'],0),
 ('proportional',['A01'],['bad_actor'],0),
 ('uniform',['soma_base_fit_mhr_params'],[],0),
]):
 d=out/str(i);folder=d/('motions_'+variant)/'bvh';folder.mkdir(parents=True)
 shape=d/'shapes'/('soma_uniform_fit_mhr_params' if variant=='uniform' else 'soma_proportion_fit_mhr_params');shape.mkdir(parents=True)
 (d/'soma_assets').mkdir()
 for actor in actors:(shape/(actor+'.npz')).touch()
 for motion in motions:(folder/(motion+'.bvh')).write_text('Not a BVH: template inventory must not open this file.\n')
 config=d/'config.json';config.write_text(json.dumps({'extends':[],'robot':{'name':'fixture','xml':str(root/'assets/mimickit/humanoid.xml'),'point_cloud_center':'body:pelvis'},'motion':{'data':None}}))
 batch=d/'batch.json';batch.write_text(json.dumps({'batch':{'motion_folder':str(folder),'patterns':['*.bvh'],'output_root':str(d/'output'),'temp_config_root':str(d/'configs'),'retarget_gpus':'none','correspondence_workers':2},'motion':{'max_frames':0}}))
 args=['--config',str(config),'--batch-config',str(batch),'--correspondence-only','--dry-run','--limit',str(limit)]
 expected=None;codes=[];errors=[]
 for label,command in [('reference',[sys.executable,str(root/'scripts/humanoid_retarget_pipeline_batch.py')]),('native',[str(binary),'batch','--root',str(root)])]:
  with (d/(label+'.log')).open('w') as log:p=subprocess.run(command+args,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
  codes.append(p.returncode)
  if p.returncode:
   logtext=(d/(label+'.log')).read_text()
   if label=='reference':
    line=next(x for x in reversed(logtext.splitlines()) if re.match(r'\w+(Error|Interrupt): ',x))
    category,message=line.split(': ',1)
    if category=='KeyError':message=ast.literal_eval(message)
    errors.append({'error':category,'message':message})
   else:errors.append(next(json.loads(x) for x in reversed(logtext.splitlines()) if x.startswith('{') and '"error"' in x))
  if p.returncode==0:
   summary=d/'output/fixture/correspondence_summary.json';actual=json.loads(summary.read_text());summary.unlink()
   if label=='reference':expected=actual
   else:assert actual==expected,(i,actual,expected)
 assert (codes[0]==0)==(codes[1]==0),(i,codes)
 if errors:assert errors[0]==errors[1],(i,errors)
 reports.append({'fixture':i,'variant':variant,'motions':len(motions),'shapes':len(actors),'limit':limit,'exact' if not codes[0] else 'both_rejected':True})
(out/'report.json').write_text(json.dumps(reports,indent=2)+'\n');print(len(reports),'deferred inventory cases checked')
