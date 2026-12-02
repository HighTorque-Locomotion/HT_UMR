"""Whole native HiPHI batch oracle: object dedup, shared slots, output, reuse."""
import os, sys, json, shutil, subprocess
from pathlib import Path
import numpy as np
workers=int(os.environ.get('UMR_HIPHI_BATCH_WORKERS','2'))
binary,repo,fixture,directory=sys.argv[1:];p=Path(directory);p.mkdir(parents=True,exist_ok=False);f=Path(fixture)
shutil.copytree(f/'object_meshes',p/'object_meshes');shutil.rmtree(p/'object_meshes'/'object_collision',ignore_errors=True)
for file in (p/'object_meshes').glob('*.xml'):file.unlink()
for key in ('clip_a','clip_b'):
 seq=p/'data'/key;seq.mkdir(parents=True);shutil.copy2(f/'source'/'metadata.json',seq/'metadata.json');shutil.copytree(f/'source'/'object_tracks',seq/'object_tracks')
 fields={x.stem:np.load(x) for x in (f/'source').glob('*.npy')};fields['coordinate_up']=np.array('z')
 if key=='clip_b':
  fields['poses']=fields['poses'][:23];fields['trans']=fields['trans'][:23]
 np.savez_compressed(seq/'motion_actor_smplx.npz',**fields)
c=json.loads((f/'config.json').read_text());c['correspondence']['shared_config']='/home/sunteng/HPXLoco_ht/native_full_20261201/shared_full_config/config.json';(p/'config.json').write_text(json.dumps(c));(p/'defaults.json').write_text('{}');(p/'batch.json').write_text(json.dumps(dict(batch=dict(data_root=str(p),output_root=str(p/'out'),workers=workers,object_workers=workers,retarget_gpus='0',progress_bars=bool(os.environ.get('UMR_HIPHI_TEST_PROGRESS'))),retarget=dict(stream_chunk_frames=7))))
args=['--config',str(p/'config.json'),'--defaults',str(p/'defaults.json'),'--batch-config',str(p/'batch.json')]
for mode,prefix in [('reference',[sys.executable,str(Path(repo)/'scripts/humanoid_retarget_pipeline_hiphi_batch.py')]),('native',[binary,'hiphi-batch','--root',repo])]:
 with (p/(mode+'.log')).open('w') as log:subprocess.run(prefix+args,stdout=log,stderr=subprocess.STDOUT,check=True)
 if mode=='reference':
  shutil.copytree(p/'out',p/'reference');shutil.rmtree(p/'out');shutil.rmtree(p/'object_meshes'/'object_collision')
  for file in (p/'object_meshes').glob('*.xml'):file.unlink()
for expected in (p/'reference').rglob('*.npz'):
 actual=p/'out'/expected.relative_to(p/'reference')
 with np.load(expected,allow_pickle=True) as a,np.load(actual,allow_pickle=True) as b:
  assert a.files==b.files
  for key in a.files:assert a[key].shape==b[key].shape and a[key].dtype==b[key].dtype and (np.array_equal(a[key],b[key]) if a[key].dtype.hasobject else a[key].tobytes()==b[key].tobytes()),key
if os.environ.get('UMR_HIPHI_TEST_PROGRESS'):
 log=(p/'native.log').read_text();assert '[clip_a] progress=' in log and '[clip_b] progress=' in log
summary=p/'out'/'unitree_g1'/'batch_summary.json';a=json.loads((p/'reference'/'unitree_g1'/'batch_summary.json').read_text());b=json.loads(summary.read_text())
for key in ('robot','data_root','sequence_count','sequences','object_workers','retarget_workers','retarget_cpu_threads','retarget_gpus','stream_chunk_frames','correspondence'):assert a[key]==b[key],key
assert len(b['objects'])==1 and b['objects'][0]['status']=='prepared'
assert [x['status'] for x in b['results']]==['ok','ok']
with (p/'reuse.log').open('w') as log:subprocess.run([binary,'hiphi-batch','--root',repo]+args,stdout=log,stderr=subprocess.STDOUT,check=True)
b=json.loads(summary.read_text());assert [x['status'] for x in b['results']]==['skipped','skipped'];assert b['objects'][0]['status']=='reused'
print(json.dumps(dict(exact=True,trajectories=2,frames=[37,23],workers=workers,unique_objects=1,warm_reuse=True)),flush=True)
