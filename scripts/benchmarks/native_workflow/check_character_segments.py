"""Offline segment selection/cost/contact parity, including equal distances."""
import json,sys,subprocess
from pathlib import Path
import numpy as np
root,binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import retarget_body_segment_surface_character as ref
rng=np.random.default_rng(114)
reports=[]
for case in range(8):
 p=out/str(case);p.mkdir();n=217 if case<6 else case-6
 parts=rng.integers(0,17,n,dtype=np.int32)
 points=rng.normal(size=(n,3)).astype(np.float32)*.05 if case%2 else rng.integers(-2,3,(n,3)).astype(np.float32)*.01
 config={} if case<4 else {'solver':{'character_body_segment':{'cost_config':{'head':{'sample_slots':1,'point_cost':.7},'left_foot':{'sample_slots':0,'normal_cost':.3}}}}}
 ref.configure_character_body_segment_surface(config)
 selected,_=ref.sample_character_segment_slots(ref.character_body_segment_slot_groups(parts),ref.character_segment_sample_counts(),case)
 contacts=ref.compute_character_source_self_contact_maps(points[None],selected,parts,threshold=.1,max_pairs=11 if case%3 else 0)[0]
 expected={'selected':selected,'point_costs':ref.character_surface_slot_costs_from_segments(n,parts,'point_cost','test'),'normal_costs':ref.character_surface_slot_costs_from_segments(n,parts,'normal_cost','test'),**contacts}
 (p/'config.json').write_text(json.dumps(config));np.savez(p/'input.npz',parts=parts,points=points)
 subprocess.run([str(binary),str(p/'config.json'),str(p/'input.npz'),str(p/'actual.npz'),str(case),str(11 if case%3 else 0)],check=True)
 with np.load(p/'actual.npz') as actual:
  for k,x in expected.items():
   y=actual[k];assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(case,k,x.shape,y.shape)
 reports.append({'case':case,'slots':n,'exact':True})
(out/'report.json').write_text(json.dumps(reports,indent=2)+'\n');print(reports)
