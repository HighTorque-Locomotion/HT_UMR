"""Shape-only workflow parity, including original HOME and tilde discovery."""
import json, os, subprocess, sys
from pathlib import Path
binary,scripts,base,shape,assets,work=sys.argv[1:]
p=Path(work);p.mkdir(parents=True,exist_ok=False)
home=p/'home';(home/'boneseed_soma_proportional_samples').mkdir(parents=True)
(home/'boneseed_soma_proportional_samples/soma_assets').symlink_to(assets,target_is_directory=True)
for mode in ['explicit','home','tilde']:
    c=json.loads(Path(base).read_text())
    c['smpl_template']=dict(type='soma',source='shape',use_betas=False,name='soma_shape',soma_shape_params_path=shape,soma_device='cpu')
    if mode=='explicit':c['smpl_template']['soma_assets_path']=assets
    env=dict(os.environ,HOME=str(home),UMR_DATASET_POINTS='32',UMR_SOMA_DEVICE='cpu')
    env.pop('UMR_SOMA_ASSETS_PATH',None)
    if mode=='tilde':env['UMR_SOMA_ASSETS_PATH']='~/boneseed_soma_proportional_samples/soma_assets'
    config=p/(mode+'.json');config.write_text(json.dumps(c,indent=2))
    subprocess.run([sys.executable,str(Path(__file__).with_name('check_correspondence_dataset.py')),binary,scripts,str(config),str(p/mode)],env=env,check=True)
print(json.dumps(dict(exact=True,cases=['explicit','home','tilde'])))
