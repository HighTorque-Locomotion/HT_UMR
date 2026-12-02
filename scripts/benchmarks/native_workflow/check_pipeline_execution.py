"""Cold all-stage and warm-reuse oracle, with each run using identical output paths."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np,torch
binary,scripts,base,work=sys.argv[1:]
sys.path.insert(0,scripts)
import humanoid_retarget_pipeline as p
root=Path(work);root.mkdir(parents=True,exist_ok=True);output=root/'output';reference=root/'reference'
assert not output.exists() and not reference.exists(),'Use a fresh test directory'
cfg=p.load_config(Path(base));corr=cfg.setdefault('correspondence',{});dataset=corr.setdefault('dataset',{});train=corr.setdefault('train',{})
dataset.update(out=str(output/'dataset.npz'),num_points=256)
train.update(out_dir=str(output/'train'),epochs=3,batch_size=2,save_every=2,log_every=1,device='cuda')
train.setdefault('extra_args',{}).update(latent_dim=32,hidden_dim=24)
corr['slots']=str(output/'train/correspondence_slots_final.npz');cfg.setdefault('retarget',{})['out']=str(output/'result.npz');cfg.setdefault('motion',{})['max_frames']=12
config=root/'config.json';config.write_text(json.dumps(cfg,indent=2))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
flags=['--config',str(config),'--stage','all','--skip-view']
with (root/'oracle.log').open('w') as log:subprocess.run([sys.executable,str(Path(scripts)/'humanoid_retarget_pipeline.py'),*flags],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
shutil.copytree(output,reference);shutil.rmtree(output)
with (root/'native.log').open('w') as log:subprocess.run([binary,'pipeline','--root',str(p.ROOT),*flags],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
def equal(a,b,key):
 if isinstance(a,torch.Tensor):assert isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and a.cpu().numpy().tobytes()==b.cpu().numpy().tobytes(),key
 elif isinstance(a,np.ndarray):assert isinstance(b,np.ndarray) and a.dtype==b.dtype and a.shape==b.shape and (np.array_equal(a,b) if a.dtype.hasobject else a.tobytes()==b.tobytes()),key
 elif isinstance(a,dict):
  assert list(a)==list(b),key
  for k in a:equal(a[k],b[k],key+'.'+str(k))
  if hasattr(a,'_metadata'):equal(a._metadata,b._metadata,key+'._metadata')
 elif isinstance(a,(list,tuple)):
  assert type(a)==type(b) and len(a)==len(b),key
  for i,(x,y) in enumerate(zip(a,b)):equal(x,y,key+'.'+str(i))
 else:assert type(a)==type(b) and (a==b or isinstance(a,float) and np.isnan(a) and np.isnan(b)),(key,a,b)
files=[]
for file in reference.rglob('*'):
 if not file.is_file():continue
 rel=file.relative_to(reference);native=output/rel;assert native.exists(),rel
 if file.suffix=='.npz':
  a=np.load(file,allow_pickle=True);b=np.load(native,allow_pickle=True);assert a.files==b.files,rel
  for k in a.files:equal(a[k],b[k],str(rel)+'.'+k)
 elif file.suffix=='.pt':equal(torch.load(file,weights_only=False,map_location='cpu'),torch.load(native,weights_only=False,map_location='cpu'),str(rel))
 else:assert file.read_bytes()==native.read_bytes(),rel
 files.append(str(rel))
before={str(f.relative_to(output)):(hashlib.sha256(f.read_bytes()).hexdigest(),f.stat().st_mtime_ns) for f in output.rglob('*') if f.is_file()}
with (root/'reuse.log').open('w') as log:subprocess.run([binary,'pipeline','--root',str(p.ROOT),*flags],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
after={str(f.relative_to(output)):(hashlib.sha256(f.read_bytes()).hexdigest(),f.stat().st_mtime_ns) for f in output.rglob('*') if f.is_file()}
assert before==after,'Warm reuse rewrote files'
report=dict(exact=True,files=files,warm_reuse_unchanged=True,scope='256 points, 3 training epochs, up to 12 retarget frames; functional integration fixture, not full trajectory or speed')
(root/'parity.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
