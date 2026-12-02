"""Remove additional held-out source keys without rerunning or modifying motion arrays.
Run only on a complete local staging snapshot, with transfer into it stopped.
"""
from pathlib import Path
import argparse,csv,json,hashlib,tarfile,collections,shutil

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with p.open() as f:r=csv.DictReader(f);return r.fieldnames,list(r)
def write(p,fields,rows):
 t=p.with_suffix('.tmp')
 with t.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 t.replace(p)
def main():
 a=argparse.ArgumentParser();a.add_argument('--root',required=True);a.add_argument('--exclusions',required=True);args=a.parse_args();p=Path(args.root);ex=json.loads(Path(args.exclusions).read_text());keys={r['source_key'] for r in ex};changed=[]
 for idx in sorted((p/'archives').rglob('*.index.json')):
  s=json.loads(idx.read_text());keep=[r for r in s['records'] if r['source_key'] not in keys]
  if len(keep)==len(s['records']):continue
  archive=idx.with_name(idx.name[:-11]);assert digest(archive)==s['sha256'];allowed={r['motion_path']:r for r in keep};tmp=archive.with_suffix('.policy-tmp')
  with tarfile.open(archive,'r:gz') as source,tarfile.open(tmp,'w:gz',compresslevel=1) as dest:
   for member in source:
    if member.name in allowed:dest.addfile(member,source.extractfile(member))
  seen=set()
  with tarfile.open(tmp,'r:gz') as check:
   for member in check:
    assert member.name in allowed and member.name not in seen;seen.add(member.name);assert hashlib.sha256(check.extractfile(member).read()).hexdigest()==allowed[member.name]['sha256']
  assert seen==set(allowed);tmp.replace(archive);s.update(records=keep,sha256=digest(archive),bytes=archive.stat().st_size,policy_refined_exclusions_sha256=digest(Path(args.exclusions)));idx.write_text(json.dumps(s));changed.append(archive.relative_to(p).as_posix())
 for file in [p/'metadata/motions_index.csv',p/'metadata/quality_flags.csv',p/'metadata/self_collision_motions.csv',*(p/'manifests').glob('*.csv')]:
  fields,rows=read(file);write(file,fields,[r for r in rows if r['source_key'] not in keys])
 events=p/'metadata/quality_events.jsonl';tmp=events.with_suffix('.tmp')
 with events.open() as f,tmp.open('w') as out:
  for line in f:
   if json.loads(line)['source_key'] not in keys:out.write(line)
 tmp.replace(events)
 write(p/'metadata/excluded_crossleg.csv',list(ex[0]),ex)
 ann=p/'metadata/motion_scene_annotations.csv';fields,rows=read(ann)
 for r in rows:
  if r['source_key'] in keys:r['crossleg_excluded']='1';r['flat_ground_mimic_include']='0'
 write(ann,fields,rows)
 _,rows=read(p/'metadata/motions_index.csv');assert len({r['source_key'] for r in rows})==len(rows) and not ({r['source_key'] for r in rows}&keys);counts=collections.Counter(flag for r in rows for flag in r['quality_flags'].split(';') if flag);stats=[]
 for cat in sorted(set(r['category'] for r in rows)):
  group=[r for r in rows if r['category']==cat];stats.append(dict(category=cat,motions=len(group),hours=sum(float(r['duration_s']) for r in group)/3600,npz_bytes=sum(int(r['bytes']) for r in group),self_collision_detected=sum('self_collision_detected' in r['quality_flags'].split(';') for r in group),self_collision_over5mm=sum('self_collision_over5mm' in r['quality_flags'].split(';') for r in group)))
 write(p/'metadata/category_statistics.csv',list(stats[0]),stats);shards=[json.loads(x.read_text()) for x in sorted((p/'archives').rglob('*.index.json'))];s=json.loads((p/'metadata/statistics.json').read_text());s.update(published=len(rows),crossleg_excluded=len(ex),published_batches=dict(collections.Counter(r['batch'] for r in rows)),published_flags=dict(counts),default_flat_ground_candidates=sum(int(r['default_flat_ground_candidate']) for r in rows),hours=sum(float(r['duration_s']) for r in rows)/3600,npz_bytes=sum(int(r['bytes']) for r in rows),archive_bytes=sum(x['bytes'] for x in shards),categories=stats);(p/'metadata/statistics.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
 (p/'SHA256SUMS').write_text(''.join(x['sha256']+'  '+str(Path(x['path']).parts[-4]+'/'+Path(x['path']).parts[-3]+'/'+Path(x['path']).parts[-2]+'/'+Path(x['path']).name)+'\n' for x in shards));(p/'UNPACKED_SHA256SUMS').write_text(''.join(r['sha256']+'  '+r['motion_path']+'\n' for r in rows));(p/'PACK_COMPLETE.json').write_text(json.dumps({'motions':len(rows),'shards':len(shards),'bytes':s['archive_bytes']}));(p/'POLICY_REFINED.json').write_text(json.dumps({'excluded':len(ex),'changed_shards':changed,'published':len(rows)}));print('REFINED',len(rows),changed,flush=True)
if __name__=='__main__':main()
