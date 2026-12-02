"""Regression fixtures for reviewed dataset configuration semantics."""
import copy,json,os,subprocess,sys
from pathlib import Path
binary,scripts,config,work=sys.argv[1:]
sys.path.insert(0,scripts)
import humanoid_retarget_pipeline as pipeline
base=pipeline.load_config(Path(config));root=Path(work);root.mkdir(parents=True,exist_ok=True)
model=base.get('smplx_model_dir')
cases=[]
c=copy.deepcopy(base);c['smpl_template']={'use_betas':False};c['correspondence']['smpl_name']='custom_template';c['correspondence']['dataset']['smpl_models']=[dict(type='smplx',dir=model,genders=['neutral'],name='custom_template')];cases.append(('explicit_name',c))
c=copy.deepcopy(base);c['smpl_template']={'use_betas':False};c['correspondence']['smpl_name']='smplx_neutral';c['correspondence']['dataset']['smpl_models']=[dict(type='smplx',dir=model,genders=['neutral','definitely_missing_gender'])];cases.append(('missing_optional_gender',c))
for name,beta in [('scalar_beta',.5),('nested_beta',[[.5,.1,0.,0.,0.,0.,0.,0.,0.,0.]])]:
 c=copy.deepcopy(base);c['smpl_template']={'source':'manual','type':'smplx','gender':'neutral','betas':beta};c['correspondence']['smpl_name']='auto';cases.append((name,c))
for name,cfg in cases:
 path=root/(name+'.json');path.write_text(json.dumps(cfg,indent=2))
 subprocess.run([sys.executable,str(Path(__file__).with_name('check_correspondence_dataset.py')),binary,scripts,str(path),str(root/name)],env=dict(os.environ,UMR_DATASET_POINTS='32'),check=True)
print(json.dumps(dict(exact=True,cases=len(cases))),flush=True)
