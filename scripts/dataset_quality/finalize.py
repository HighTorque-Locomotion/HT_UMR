"""Join full audits with verified shards and derive explicit training manifests."""
from pathlib import Path
import argparse,json,csv,collections,hashlib,datetime

def write_csv(p,rows,fields=None):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--jobs',required=True);ap.add_argument('--audit',required=True);ap.add_argument('--out',required=True);ap.add_argument('--exclusions',required=True);a=ap.parse_args();p=Path(a.out);jobs=json.loads(Path(a.jobs).read_text());audit={r['source_key']:r for r in map(json.loads,Path(a.audit).read_text().splitlines())};assert len(audit)==len(jobs) and all(audit[j['source_key']]['status']=='measured' for j in jobs),'Incomplete audit or audit errors'
 shards=[json.loads(f.read_text()) for f in sorted((p/'archives').rglob('*.index.json'))];rows=[];flags=[];collisions=[];events=p/'metadata/quality_events.jsonl';events.parent.mkdir(exist_ok=True);exclusions=json.loads(Path(a.exclusions).read_text());excluded={x['source_key'] for x in exclusions};jmap={j['source_key']:j for j in jobs}
 with events.open('w') as ef:
  for shard in shards:
   for raw in shard['records']:
    key=raw['source_key'];j=jmap[key];assert key not in excluded and not j['crossleg_excluded'];r=audit[key];assert r['input_sha256']==raw['input_sha256'];m=r['metrics'];hard={'self_collision_over5mm','ground_penetration','nonfoot_ground_over10mm','joint_jump','root_jump','joint_limit_violation','quaternion_not_unit'};geometry_pass=not bool(hard&set(m['flags']));candidate=j['batch']=='strict' and j['scene_decision']=='no_object_evidence' and geometry_pass
    row={k:raw[k] for k in ['source_key','batch','category','motion_path','frames','fps','bytes','sha256','qpos_sha256','source_sha256']};row.update(archive_path=str(Path(shard['path']).relative_to(p)),duration_s=raw['frames']/120,scene_decision=j['scene_decision'],quality_flags=';'.join(m['flags']),basic_kinematic_gates_pass=int(geometry_pass),default_flat_ground_candidate=int(candidate));rows.append(row)
    ef.write(json.dumps(dict(source_key=key,standard_version=r['standard_version'],metrics=m,not_assessed=r['not_assessed']),ensure_ascii=False)+'\n')
    flags.append(dict(source_key=key,batch=j['batch'],category=j['category'],quality_flags=row['quality_flags'],self_max_mm=m['self_max_mm'],self_positive_frames=m['self_positive_frames'],self_over5mm_frames=m['self_over5mm_frames'],self_worst_frame=m['self_worst_frame'],self_worst_time_s=m['self_worst_frame']/120,self_worst_pair=';'.join(m['self_worst_pair']),ground_max_mm=m['ground_max_mm'],joint_step_max_deg=m['joint_step_max_deg'],root_step_max_deg=m['root_step_max_deg'],not_assessed=';'.join(r['not_assessed'])))
    if m['self_max_mm']>.1:collisions.append(flags[-1])
 assert len(rows)==len({r['source_key'] for r in rows})==sum(not j['crossleg_excluded'] for j in jobs)
 write_csv(p/'metadata/motions_index.csv',rows);write_csv(p/'metadata/quality_flags.csv',flags);write_csv(p/'metadata/self_collision_motions.csv',collisions,fields=list(flags[0]));write_csv(p/'metadata/excluded_crossleg.csv',exclusions)
 for name,subset in [('strict_all',[r for r in rows if r['batch']=='strict']),('recovered_opt_in',[r for r in rows if r['batch']=='recovered']),('flat_ground_candidates',[r for r in rows if r['default_flat_ground_candidate']]),('excluded_missing_scene_assets',[r for r in rows if r['scene_decision']=='exclude_missing_scene_asset']),('scene_review_required',[r for r in rows if r['scene_decision']=='hold_for_scene_review'])]:write_csv(p/'manifests'/f'{name}.csv',subset,fields=list(rows[0]))
 stats=[]
 for cat in sorted(set(r['category'] for r in rows)):
  sub=[r for r in rows if r['category']==cat];stats.append(dict(category=cat,motions=len(sub),hours=sum(r['duration_s'] for r in sub)/3600,npz_bytes=sum(r['bytes'] for r in sub),self_collision_detected=sum('self_collision_detected' in r['quality_flags'].split(';') for r in sub),self_collision_over5mm=sum('self_collision_over5mm' in r['quality_flags'].split(';') for r in sub)))
 write_csv(p/'metadata/category_statistics.csv',stats)
 counts=collections.Counter(flag for r in rows for flag in r['quality_flags'].split(';') if flag);summary=dict(version='v2.0.0',source_total=142220,complete_audited=len(jobs),published=len(rows),crossleg_excluded=len(exclusions),published_batches=dict(collections.Counter(r['batch'] for r in rows)),published_flags=dict(counts),default_flat_ground_candidates=sum(r['default_flat_ground_candidate'] for r in rows),hours=sum(r['duration_s'] for r in rows)/3600,npz_bytes=sum(r['bytes'] for r in rows),archive_bytes=sum(s['bytes'] for s in shards),categories=stats)
 (p/'metadata/statistics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));(p/'SHA256SUMS').write_text(''.join(s['sha256']+'  '+str(Path(s['path']).relative_to(p))+'\n' for s in shards));(p/'UNPACKED_SHA256SUMS').write_text(''.join(r['sha256']+'  '+r['motion_path']+'\n' for r in rows));print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
