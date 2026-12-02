from pathlib import Path
import csv,json,re,collections,hashlib
import argparse
a=argparse.ArgumentParser();a.add_argument('--metadata',required=True);a.add_argument('--out',required=True);args=a.parse_args();P=Path(args.out);P.mkdir(parents=True,exist_ok=True);src=Path(args.metadata)
rows=list(csv.DictReader(src.open()));out=[]
# Word boundaries prevent 'box' from matching 'boxing'. These are candidate rules, not official labels.
terms=re.compile(r'\b(box(?:es)?|crate|chair|bench|stool|sofa|couch|stairs?|staircase|ladder|fence|railing|obstacle|hurdle|platform|ledge|scaffold(?:ing)?|door|wall|table|shelf|shelves|crutch(?:es)?|rope|pole|barrier)\b',re.I)
for r in rows:
 props=r['content_props'].strip();explicit=props.lower() not in {'0','','none','nan','null'}
 desc=' '.join(r[k] for k in r if k.startswith('content_') and ('desc' in k or k=='content_name'))
 hits=sorted(set(x.lower() for x in terms.findall(desc)))
 cat=r['category'] in {'Object Interaction','Object Manipulation','Environments'}
 status='exclude_missing_scene_asset' if explicit else 'hold_for_scene_review' if hits or cat else 'no_object_evidence'
 key=r['move_soma_uniform_path'];key=key.replace('motions_uniform/','soma_uniform/')
 if not key.startswith('soma_uniform/'):key='soma_uniform/bvh/'+r['take_date']+'/'+r['filename']+'.bvh'
 cross_text=re.sub(r'[-_]+',' ',' '.join(r[k] for k in ['filename','content_name','content_technical_description','content_short_description','content_natural_desc_1','content_natural_desc_2','content_natural_desc_3','content_natural_desc_4','content_body_position']).lower())
 cross=bool(re.search(r'cross\s*leg|croos\s*leg|legs?\s+cross|lotus',cross_text)) and bool(re.search(r'\bsit|\bsitting|\bseated|\bmeditat|\bdozing',cross_text))
 out.append(dict(source_key=key,crossleg_excluded=int(cross),filename=r['filename'],package=r['package'],category=r['category'],official_props=props,official_object_label=int(explicit),description_keyword_hits=';'.join(hits),taxonomy_candidate=int(cat),scene_asset_verified=0,flat_ground_mimic_include=int(status=='no_object_evidence' and not cross),decision=status,description=r['content_technical_description']))
with (P/'motion_scene_annotations.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for status in ['exclude_missing_scene_asset','hold_for_scene_review','no_object_evidence']:
 selected=[x for x in out if x['decision']==status]
 (P/(status+'.txt')).write_text(''.join(x['source_key']+'\n' for x in selected))
summary=dict(total=len(out),decisions=dict(collections.Counter(x['decision'] for x in out)),official_props_top=dict(collections.Counter(x['official_props'] for x in out if x['official_object_label']).most_common(30)),metadata_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),policy='No verified matching scene assets are registered. Explicit props excluded; semantic candidates held for review. No object evidence is NOT a quality/safety certificate.')
(P/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
