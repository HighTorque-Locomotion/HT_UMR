"""Offline BONES-SEED template preloading; never opens a motion/model payload."""
import json,sys,subprocess,os
from pathlib import Path
root,binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import humanoid_retarget_pipeline_batch as ref
base={'robot':{'name':'unitree_g1','xml':str(root/'assets/mimickit/humanoid.xml'),'point_cloud_center':'body:pelvis'},'smpl_template':{'soma_lod':'low'},'motion':{'data':'unchanged.bvh'}}
reports=[]
for i,(variant,setting,shape_names,asset_dir) in enumerate([
 ('uniform',{},['soma_base_fit_mhr_params.npz'],True),
 ('proportional',{},['A20.npz','A01.npz','a02.npz','other.npz'],True),
 ('motions',{},['A01.npz'],True),
 ('plain',{},[],True),
 ('uniform',{'boneseed_preload_templates':False},[],False),
 ('uniform',{'boneseed_preload_templates':0},['soma_base_fit_mhr_params.npz'],True),
 ('proportional',{},[],True),
 ('uniform',{},[],True),
 ('uniform',{},['soma_base_fit_mhr_params.npz'],False),
 ('custom',{'custom':True},['A03.npz'],True),
]):
 d=out/str(i);folder=d/({'uniform':'motions_uniform','proportional':'motions_proportional','motions':'motions'}.get(variant,'clips'))/'bvh';folder.mkdir(parents=True)
 shape=d/'shapes'/('soma_uniform_fit_mhr_params' if variant=='uniform' else 'soma_proportion_fit_mhr_params');shape.mkdir(parents=True)
 for name in shape_names:(shape/name).touch()
 assets=d/'soma_assets'
 if asset_dir:assets.mkdir()
 batch=dict(setting)
 if batch.pop('custom',False):batch.update(correspondence_shape_root=str(shape),correspondence_soma_assets=str(assets))
 file=d/'input.json';file.write_text(json.dumps({'base':base,'batch':batch}))
 try:expected=ref.boneseed_template_configs_from_shapes(base,folder,batch);error=None
 except Exception as e:expected=None;error={"error":type(e).__name__,"message":str(e)}
 p=subprocess.run([str(binary),str(root),str(folder),str(file)],capture_output=True,text=True)
 actual=json.loads(p.stdout)
 assert actual==(error if error else expected),(i,expected,error,actual)
 reports.append({'fixture':i,'variant':variant,'error':error,'exact':True})
(out/'report.json').write_text(json.dumps(reports,indent=2)+'\n');print(len(reports),'preload cases exact')
