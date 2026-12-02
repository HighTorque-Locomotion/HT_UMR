import sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
import retarget_body_segment_surface as body
from retarget_smpl_to_humanoid_surface_vector_batch import merge_self_contact_maps
legacy='--legacy' in sys.argv
if legacy:
 from legacy_oracle import prepare
 prepare(Path(sys.argv[2]).parent)
 from umr_acceleration.source import install
 install()
rng=np.random.default_rng(1141);count=0
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 for n in [1,2,25,128,456]:
  for mode in range(3):
   points=rng.normal(size=(n,3)).astype(np.float32)
   if mode==1:points=np.round(points)
   if mode==2:points[:]=0
   parts=rng.integers(0,21,size=n,dtype=np.int32);selected=rng.permutation(n).astype(np.int32)
   groups=body.compute_source_self_contact_map_groups(points[None],selected,parts,modes=['threshold_global_topk','source_clearance_body_pair_topk'],threshold=.75,max_pairs=31,body_topk={'rightHand':3,'torso':0,'leftUpperArm':5})
   threshold=groups['threshold_global_topk'];clearance=groups['source_clearance_body_pair_topk'];merged=merge_self_contact_maps([threshold,clearance])
   mask=body.non_adjacent_segment_pair_mask(parts,selected);i,j=np.where(mask);expected={'candidates':np.stack([selected[i],selected[j]],axis=1)}
   for prefix,maps in [('threshold',threshold),('clearance',clearance),('merged',merged)]:
    item=maps[0];expected[prefix+'_pairs']=item['slot_pairs'];expected[prefix+'_distances']=item['distances']
    if len(item.get('weights',[])):expected[prefix+'_weights']=item['weights']
   ground,raw,weights=common.compute_source_slot_ground_contact(points[None]);expected.update(ground=ground[0],raw_ground=raw[0],ground_weights=weights[0])
   np.savez(p/'in.npz',points=points,parts=parts,selected=selected);subprocess.run([sys.argv[1],str(p/'in.npz'),str(p/'out.npz')],check=True)
   with np.load(p/'out.npz') as actual:
    for key,value in expected.items():assert value.shape==actual[key].shape and value.tobytes()==actual[key].tobytes(),(n,mode,key,np.max(np.abs(value-actual[key])) if value.size else 0)
   count+=1
print(json.dumps(dict(exact=True,cases=count,backend="cpp" if legacy else "native")))
