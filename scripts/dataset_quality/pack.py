"""Package canonical, pickle-free NPZ shards; never include policy-excluded motions."""
from pathlib import Path
import argparse,hashlib,json,io,tarfile,concurrent.futures,os
import numpy as np

def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def pack(task):
 jobs,target,asset_ref,names=task;target=Path(target);target.parent.mkdir(parents=True,exist_ok=True);mark=target.with_suffix(target.suffix+'.index.json');fingerprint=hashlib.sha256((json.dumps(jobs,sort_keys=True)+Path(__file__).read_text()).encode()).hexdigest()
 if target.exists() and mark.exists():
  old=json.loads(mark.read_text())
  if old['fingerprint']==fingerprint and digest(target)==old['sha256']:return old
  raise RuntimeError('Existing shard differs: '+str(target))
 records=[];tmp=target.with_suffix('.partial')
 with tarfile.open(tmp,'w:gz',compresslevel=1) as tar:
  for j in jobs:
   assert not j['crossleg_excluded'];p=Path(j['input']);input_sha=digest(p)
   with np.load(p,allow_pickle=j['batch']=='recovered') as z:
    q=z['qpos'];ids=z['frame_ids'];assert q.shape==(j['frames'],29) and np.isfinite(q).all() and np.array_equal(ids,np.arange(len(q)))
    sha=str(z['source_sha256']) if 'source_sha256' in z else digest(str(z['source_data'].reshape(-1)[0]))
    scale=float(z['source_scale']) if 'source_scale' in z else float(z['smpl_scale'].reshape(-1)[0]);buf=io.BytesIO()
    np.savez_compressed(buf,qpos=q,fps=np.array(120,dtype=np.int64),frame_ids=ids.astype(np.int32),robot_xml=np.array(asset_ref),joint_names=np.asarray(names,dtype=str),archive_member=np.array(j['source_key']),source_sha256=np.array(sha),method=np.array('UMR'),run_fingerprint=np.array('v2.0.0-strict-20261129' if j['batch']=='strict' else 'v2.0.0-recovery-20261130'),source_scale=np.array(scale))
    raw=buf.getvalue();qhash=hashlib.sha256(q.tobytes()).hexdigest()
   # Round-trip verification before archiving, including no pickle and bit-identical trajectory.
   with np.load(io.BytesIO(raw),allow_pickle=False) as test:
    for k in test.files:assert test[k].dtype!=object
    assert hashlib.sha256(test['qpos'].tobytes()).hexdigest()==qhash
   info=tarfile.TarInfo(j['archive_path']);info.size=len(raw);info.mtime=0;info.uid=info.gid=0;info.mode=0o644;tar.addfile(info,io.BytesIO(raw))
   records.append(dict(source_key=j['source_key'],batch=j['batch'],category=j['category'],motion_path=j['archive_path'],frames=j['frames'],fps=120,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),qpos_sha256=qhash,input_sha256=input_sha,source_sha256=sha,scene_decision=j['scene_decision']))
 # Verify archive membership and every member payload, not just tar header listing.
 with tarfile.open(tmp,'r:gz') as tar:
  for r in records:
   member=tar.next();assert member.name==r['motion_path'];assert hashlib.sha256(tar.extractfile(member).read()).hexdigest()==r['sha256']
  assert tar.next() is None
 tmp.replace(target);result=dict(fingerprint=fingerprint,path=str(target),bytes=target.stat().st_size,sha256=digest(target),records=records);mark.write_text(json.dumps(result));print('PACKED',target,len(records),flush=True);return result

def main():
 a=argparse.ArgumentParser();a.add_argument('--jobs',required=True);a.add_argument('--out',required=True);a.add_argument('--xml',required=True);a.add_argument('--asset-ref',default='assets/piplus_40v_0908/piplus_40v_260908_no_hyperextension.xml');a.add_argument('--workers',type=int,default=4);args=a.parse_args();import mujoco;m=mujoco.MjModel.from_xml_path(args.xml);names=[m.joint(j).name for j in range(m.njnt)];jobs=json.loads(Path(args.jobs).read_text());tasks=[];out=Path(args.out)
 for batch,cat in sorted(set((j['batch'],j['category']) for j in jobs)):
  group=sorted([j for j in jobs if j['batch']==batch and j['category']==cat and not j['crossleg_excluded']],key=lambda j:j['source_key']);chunk=[];size=0;part=0
  for j in group:
   if chunk and (len(chunk)>=5000 or size>=512*1024**2):
    tasks.append((chunk,str(out/'archives'/batch/cat/f'part-{part:03d}.tar.gz'),args.asset_ref,names));chunk=[];size=0;part+=1
   chunk.append(j);size+=Path(j['input']).stat().st_size
  if chunk:tasks.append((chunk,str(out/'archives'/batch/cat/f'part-{part:03d}.tar.gz'),args.asset_ref,names))
 with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:results=list(pool.map(pack,tasks))
 rows=[r for shard in results for r in shard['records']];assert len(rows)==len({r['source_key'] for r in rows})==sum(not j['crossleg_excluded'] for j in jobs)
 (out/'PACK_COMPLETE.json').write_text(json.dumps({'motions':len(rows),'shards':len(results),'bytes':sum(r['bytes'] for r in results)}))
if __name__=='__main__':main()
