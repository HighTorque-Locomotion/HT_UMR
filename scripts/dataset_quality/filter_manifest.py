"""Filter a CSV motion manifest before training; never alter trajectory files."""
import argparse,csv
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('input_csv');p.add_argument('output_csv');p.add_argument('--annotations',required=True);p.add_argument('--key-column',default='source_key');a=p.parse_args()
policy={r['source_key']:r for r in csv.DictReader(Path(a.annotations).open())}
rows=list(csv.DictReader(open(a.input_csv)));assert rows and a.key_column in rows[0]
keep=[];reject=[]
for row in rows:
 key=row[a.key_column].replace('motions_uniform/','soma_uniform/');rule=policy.get(key)
 if rule and rule['flat_ground_mimic_include']=='1':keep.append(row)
 else:reject.append(dict(row,scene_filter_reason=rule['decision'] if rule else 'unmatched_source_key'))
assert Path(a.input_csv).resolve()!=Path(a.output_csv).resolve(),'Do not overwrite the original manifest'
with open(a.output_csv,'w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(keep)
with open(a.output_csv+'.excluded.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=[*rows[0],'scene_filter_reason']);w.writeheader();w.writerows(reject)
print(f'Kept {len(keep)}; excluded/held {len(reject)}. Other quality filters still required.')
