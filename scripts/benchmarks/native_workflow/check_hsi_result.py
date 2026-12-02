import sys,tempfile,json,subprocess,os
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2]+'/scripts')
import humanoid_retarget_pipeline_hsi_hoi as reference
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);source=p/'source';source.mkdir()
 for k,v in dict(poses=np.zeros((13,165)),trans=np.zeros((13,3)),betas=np.zeros(10)).items():np.save(source/(k+'.npy'),v)
 motion=reference.export_standard_motion_npz('actor',source,p/'work',False)
 for case in range(5):
  config=dict(motion=dict(start=1,end=12,stride=2,max_frames=4),hsi_hoi=dict(object=dict(convert_y_up='false',ground_align=True,floor_y=.012,ground_offset=.3)))
  data=dict(qpos=np.zeros((4,36)),fps=np.array(30.),frame_ids=np.arange(4),robot_xml=np.array('robot.xml'),source_data=np.array('old'),source_sequence_key=np.array('old'),source_format=np.array('old'),discard=np.array(7))
  a=p/'a.npz';b=p/'b.npz';np.savez(a,**data);np.savez(b,**data)
  config_path=p/'config.json';config_path.write_text(json.dumps(config))
  reference.patch_result_with_samp_metadata(a,config,'actor',source,motion,False)
  subprocess.run([sys.argv[1],str(b),str(config_path),'actor',str(source),str(motion),'patch'],check=True)
  with np.load(a) as aa,np.load(b) as bb:
   assert aa.files==bb.files
   for k in aa.files:assert aa[k].dtype==bb[k].dtype and aa[k].shape==bb[k].shape and aa[k].tobytes()==bb[k].tobytes(),k
  if case==1:config['motion']['max_frames']=3
  if case==2:
   with np.load(b) as f:d={k:f[k] for k in f.files}
   d['forbidden']=np.zeros(1);np.savez(b,**d)
  if case==3:os.utime(source/'poses.npy',ns=(a.stat().st_mtime_ns+10**9,a.stat().st_mtime_ns+10**9))
  if case==4:
   with np.load(b) as f:d={k:f[k] for k in f.files}
   d['source_sequence_key']=np.array('wrong');np.savez(b,**d)
  config_path.write_text(json.dumps(config))
  expected=reference.hsi_result_compatible(b,config,motion,'actor',source)
  actual=subprocess.check_output([sys.argv[1],str(b),str(config_path),'actor',str(source),str(motion),'check'],text=True).strip()=='true'
  assert actual==expected,(case,actual,expected)
  print(json.dumps(dict(exact=True,case=case,compatible=actual)),flush=True)
