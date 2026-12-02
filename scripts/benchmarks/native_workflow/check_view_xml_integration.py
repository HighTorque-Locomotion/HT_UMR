"""Exact object qpos comparison through the native public viewer entrypoint."""
import sys,json,subprocess,os,tempfile
from pathlib import Path
import numpy as np,mujoco
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
ref.ROOT=directory;ref.ELEMENTS_ROOT=directory
xml=directory/'robot.xml';xml.write_text('<mujoco><worldbody><body name="robot"><freejoint/><geom name="ball" type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
objects=directory/'objects';objects.mkdir();(objects/'box.xml').write_text('<mujoco><worldbody><body name="object"><geom name="shape" type="box" size=".1 .2 .3" mass="1" rgba=".8 .2 .1 .9"/></body></worldbody></mujoco>')
rng=np.random.default_rng(887);rows=np.column_stack([rng.normal(size=(7,3)),rng.normal(size=(7,4))]);np.savetxt(objects/'prop_box.csv',rows,delimiter=',',header='px,py,pz,qx,qy,qz,qw',comments='')
(objects/'box.obj').write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n')
reports=[]
for case in range(18):
 p=directory/str(case);p.mkdir();result=p/'input.npz';qpos=np.tile([0.,0.,1.,1.,0.,0.,0.],(5,1));frames=np.array([4,2,0,6,8],np.int32)
 np.savez(result,qpos=qpos,robot_xml=str(xml),source_object_dir=str(objects),frame_ids=frames,viewer_object_motion_in_retarget_frame=np.array(case>=3),noitom_floor_y=np.array(.23),smpl_scale=np.array(.71))
 cli=['--result',str(result),'--source-slot-offset','-1','0','0','--robot-object-offset','.3','0','0','--start','1','--end','4']
 if case>=6:cli+=['--object-render-source','obj']
 if case>=12:
  (directory/'object_meshes').mkdir(exist_ok=True)
  (objects/'metadata.json').write_text(json.dumps({'dataset':'hiphi','objects':[{'object_id':'box','mesh_path':str(objects/'box.obj'),'trajectory_path':str(objects/'prop_box.csv')}]}))
  with np.load(result) as z:updated={k:z[k] for k in z.files}
  np.savez(result,**{**updated,'source_format':'hiphi_smplx'})
 if case%3==1:cli+=['--no-show-source-objects']
 if case%3==2:cli+=['--no-show-robot-objects']
 sys.argv=['oracle',*cli];args=ref.parse_args()
 with np.load(result) as fields,tempfile.TemporaryDirectory() as tmp:
  ids=np.arange(1,4,dtype=np.int32);prepared=ref.prepare_source_objects(args,fields,ids,tmp);loadxml,temporary=ref.patch_legacy_xml_paths(xml,prepared,args.source_object_alpha);model=mujoco.MjModel.from_xml_path(str(loadxml));ref.bind_source_object_freejoints(model,prepared)
  playback=ref.expand_qpos_to_model(qpos[ids],model,'qpos',prepared);data=mujoco.MjData(model);expected=[]
  for i,q in enumerate(playback):data.qpos[:]=q;ref.apply_source_object_motion(data,prepared,i);expected.append(data.qpos.copy())
  expected=np.array(expected)
  if temporary:Path(temporary).unlink()
 audit=p/'audit.npz'
 run_args=['--dry-run']
 if case in [2,8,17]:
  args.record_video=p/'reference.mp4';args.record_width=320;args.record_height=240
  ref.record_video(args,model,mujoco.MjData(model),playback,30.,None,None,None,prepared)
  run_args=['--record-video',str(p/'native.mp4'),'--record-width','320','--record-height','240']
 subprocess.run([str(binary),'view','--root',str(repo),*cli,*run_args],check=True,env={**os.environ,'UMR_VIEW_WORKFLOW_AUDIT':str(audit)})
 if case in [2,8,17]:assert (p/'native.mp4').stat().st_size>0

 with np.load(audit) as z:
  actual=z['playback.qpos'];assert expected.shape==actual.shape and expected.dtype==actual.dtype and expected.tobytes()==actual.tobytes(),(case,np.max(abs(expected-actual)))
  for key in ['geom_pos','geom_quat','geom_size','geom_rgba','geom_type','geom_dataid','body_pos','body_quat','mesh_vert','mesh_face']:
   a=getattr(model,key);b=z['model.'+key];assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(case,key)
 reports.append(dict(case=case,frames=3,objects=len(prepared),qpos_exact=True,model_fields_exact=10,recorded=case in [2,8,17],pixel_equivalence_claim=False))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
