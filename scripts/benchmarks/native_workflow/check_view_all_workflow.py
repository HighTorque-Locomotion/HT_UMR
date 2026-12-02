"""All-mode qpos concatenation and source-cloud oracle at the viewer boundary."""
import sys,json,subprocess,os
from pathlib import Path
import numpy as np,mujoco
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
rng=np.random.default_rng(702);reports=[]
robots=[('g1',Path('/home/sunteng/HPXLoco_ht/GMR/assets/unitree_g1/g1_mocap_29dof.xml')),('pipluspro',repo/'assets/PiPlusPro/xml/PiPlusPro_S_12L10A2G2H1W_ZedMini.xml')]
for case,scale in enumerate([.73,0.,1e50,-1.34,float('nan'),1.]):
 root=directory/str(case);root.mkdir();ref.ROOT=root;ref.ELEMENTS_ROOT=root;ref.ALL_RETARGET_RESULTS=[]
 for i,(name,xml) in enumerate(robots):
  model=mujoco.MjModel.from_xml_path(str(xml));q=np.tile(model.qpos0,(5+2*i,1));q[:,2]=1.;q[:,1]=-0.;q[:,0]=np.arange(len(q))*.01
  result=root/'output'/f'{name}_retarget'/f'smpl_motion_{name}.npz';result.parent.mkdir(parents=True)
  fields=dict(qpos=q,robot_xml=str(xml),fps=np.array(30.+i))
  if i==0:fields.update(source_points=rng.normal(size=(len(q),0 if case==5 else 12,3)).astype(np.float32),smpl_scale=np.array(scale))
  np.savez(result,**fields);ref.ALL_RETARGET_RESULTS.append((name,result))
 cli=['--all','--start','1','--end','4','--all-spacing','1.7','--all-show-smpl-points','--source-slot-stride','2','--source-slot-max','4','--record-video',str(root/'native.mp4'),'--record-width','320','--record-height','240']
 sys.argv=['oracle',*cli];args=ref.parse_args();captured={};original=ref.record_video
 def capture(args,model,data,q,fps,source,*rest):
  captured['q']=q.copy();captured['source']=source
 ref.record_video=capture
 try:ref.run_all_mode(args)
 finally:ref.record_video=original
 audit=root/'audit.npz'
 if case==0:
  args.record_video=root/'reference.mp4';ref.run_all_mode(args)
 subprocess.run([str(binary),'view','--root',str(root),*cli,*([] if case==0 else ['--dry-run'])],check=True,env={**os.environ,'UMR_VIEW_WORKFLOW_AUDIT':str(audit)})
 if case==0:assert (root/'native.mp4').stat().st_size>0

 with np.load(audit) as z:
  expected={'playback.qpos':captured['q'],**{'source.'+k:np.asarray(v) for k,v in captured['source'].items()}}
  for key,a in expected.items():
   b=z[key];assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(case,key,a.dtype,b.dtype,np.nanmax(abs(a-b)) if a.size else 0)
 reports.append(dict(case=case,fields_exact=list(expected),frames=3,robots=2,recorded=case==0,pixel_equivalence_claim=False))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
