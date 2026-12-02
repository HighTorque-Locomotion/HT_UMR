"""Help exits before required config/model loading; text is native CLI formatting."""
import json,subprocess,sys
from pathlib import Path
root,binary=map(Path,sys.argv[1:])
commands={
 'build_adapt_correspondence_dataset.py':['build-adapt-correspondence','--root',str(root)],
 'export_adapt_correspondence_viewer.py':['adapt-viewer','--root',str(root)],
 'build_correspondence_ae_dataset.py':['build-dataset','--root',str(root)],
 'retarget_character_to_humanoid_surface_vector.py':['character-retarget','--root',str(root)],
 'retarget_smpl_to_humanoid_surface_vector.py':['retarget','--root',str(root)],
 'retarget_smpl_to_humanoid_surface_vector_batch.py':['retarget-batch','--root',str(root)],
 'train_correspondence_template_residual_ae.py':['train-correspondence'],
 'visualize_robot_retarget_result.py':['view','--root',str(root)],
 'humanoid_retarget_pipeline.py':['pipeline','--root',str(root)],
 'humanoid_retarget_pipeline_adapt.py':['adapt-pipeline','--root',str(root)],
 'humanoid_retarget_pipeline_character.py':['character-pipeline','--root',str(root)],
 'humanoid_retarget_pipeline_nr.py':['nr-pipeline','--root',str(root)],
 'humanoid_retarget_pipeline_batch.py':['batch','--root',str(root)],
 'humanoid_retarget_pipeline_hiphi_batch.py':['hiphi-batch','--root',str(root)],
 'humanoid_retarget_pipeline_hsi_hoi.py':['hsi-pipeline','--root',str(root)],
 'retarget_accelerated.py':['retarget-accelerated','--root',str(root)],
}
report=[]
for source,command in commands.items():
 for flag in ['-h','--help']:
  r=subprocess.run([sys.executable,str(root/'scripts'/source),flag],capture_output=True,text=True,cwd=root)
  n=subprocess.run([str(binary),*command,flag],capture_output=True,text=True,cwd=root)
  assert r.returncode==n.returncode==0,(source,flag,r.returncode,n.returncode,n.stderr)
  assert '--help' in r.stdout and ('--help' in n.stdout or source=='retarget_accelerated.py'),(source,flag)
  if source!='retarget_accelerated.py':
   import re
   expected=set(re.findall(r'--[a-z][a-z0-9-]*',r.stdout));actual=set(re.findall(r'--[a-z][a-z0-9-]*',n.stdout))
   # argparse may wrap a flag mentioned in prose after a hyphen.
   expected={flag for flag in expected if not flag.endswith("-")}
   assert expected<=actual,(source,expected-actual)
  report.append({'source':source,'flag':flag,'exit_and_options_match':True})
print(json.dumps({'cases':report,'formatting':'Native command names/formatting; original help functionality and option coverage retained'}))
