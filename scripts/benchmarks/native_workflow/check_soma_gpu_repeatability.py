"""Offline repeatability audit; production operators and precision are unchanged."""
import argparse,json,os,sys,subprocess,hashlib,itertools
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--reference-root',required=True);p.add_argument('--out',required=True);p.add_argument('--reference-source',action='store_true');p.add_argument('--repeats',type=int,default=5);a=p.parse_args()
r=Path(a.root); ref=Path(a.reference_root); w=Path(a.out)
fixture=r/'boneseed_source_integration'; motion=fixture/'motions_proportional/A021_motion.bvh';shape=fixture/'shapes/soma_proportion_fit_mhr_params/A021.npz';assets=fixture/'soma_assets'
if a.reference_source:
 sys.path.insert(0,str(ref/'scripts'))
 from soma_source import load_soma_bvh_motion,boneseed_template_vertices_joints_faces,soma_motion_vertices_joints
 seq=load_soma_bvh_motion(motion);seq.update(soma_shape_params_path=str(shape),soma_assets_path=str(assets),soma_lod='mid',soma_device='cuda:0')
 v,j,f,_=boneseed_template_vertices_joints_faces(seq)
 mv,mj,mf=soma_motion_vertices_joints(seq,np.arange(seq['num_frames']),batch_size=7,zero_fingers=True)
 np.savez(w,template_points=v,template_joints=j,template_faces=f,vertices=mv,joints=mj,faces=mf);sys.exit(0)
w.mkdir(parents=True,exist_ok=False)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',UMR_SOMA_DEVICE='cuda:0',UMR_SOMA_ASSETS_PATH=str(assets),UMR_WARP_ROOT='/home/sunteng/HPXLoco_ht/UMR/.venv/lib/python3.12/site-packages/warp',UMR_WARP_SOURCES=str(r/'native/reference/soma_warp'),UMR_WARP_CACHE=str(w/'warp_cache'))
report={'status':'running','fixture':'existing synthetic 37-frame BONES-SEED BVH with nonzero A021 identity; not production motion quality validation','source_repeats_each':a.repeats,'workflow_repeats_each':3,'dtype':'unchanged production dtype','deterministic_algorithms_override':False,'runs':[]}
def save(): (w/'report.json').write_text(json.dumps(report,indent=2))
def run(cmd,stem):
 with (w/(stem+'.log')).open('w') as f: q=subprocess.run(list(map(str,cmd)),cwd=ref,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=300)
 report['runs'].append({'case':stem,'command':list(map(str,cmd)),'exit_code':q.returncode});save()
 if q.returncode: raise RuntimeError(stem)
def read(path,source=False):
 with np.load(path,allow_pickle=True) as f:d={k:f[k] for k in f.files}
 if source and 'template_t_pose_world' in d:d['template_joints']=d['template_t_pose_world'][:,:3,3]
 return d
def diff(x,y):
 assert x.shape==y.shape and x.dtype==y.dtype
 if x.dtype.kind not in 'fc': return {'exact':np.array_equal(x,y)}
 z=np.abs(x.astype(np.float64)-y.astype(np.float64));return {'max_abs':float(z.max(initial=0)),'mean_abs':float(z.mean()),'p99_abs':float(np.quantile(z,.99)),'unequal':int(np.count_nonzero(x!=y)),'finite':bool(np.isfinite(x).all() and np.isfinite(y).all())}
def summarize(group0,group1,keys,self_pair=False):
 pairs=list(itertools.combinations(group0,2)) if self_pair else list(itertools.product(group0,group1));out={}
 for k in keys:
  ds=[diff(x[k],y[k]) for x,y in pairs];out[k]={kk:(all(d[kk] for d in ds) if kk in ('exact','finite') else max(d[kk] for d in ds)) for kk in ds[0]}
 return {'pairs':len(pairs),'maximum_over_pairs':out}
try:
 groups={k:[] for k in ['reference','native']}
 for i in range(a.repeats):
  for kind in ['reference','native']:
   stem=f'source_{kind}_{i}';out=w/(stem+'.npz')
   cmd=[sys.executable,__file__,'--root',r,'--reference-root',ref,'--out',out,'--reference-source'] if kind=='reference' else [r/'parallel_build/umr-test-soma-mhr-source',motion,shape,assets,'mid','cuda:0','7','1',out]
   run(cmd,stem);groups[kind].append(read(out,True))
 keys=['template_points','template_joints','template_faces','vertices','joints','faces']
 report['source']={k:summarize(groups[k],None,keys,True) for k in groups};report['source']['cross']=summarize(groups['reference'],groups['native'],keys);save()
 config=json.loads((fixture/'config.json').read_text());config['retarget']['decoupled_source_preprocess']=False;config['retarget']['smplx_device']='cuda';cp=w/'config.json';cp.write_text(json.dumps(config,indent=2))
 groups={k:[] for k in ['reference','native']}
 for i in range(3):
  for kind in ['reference','native']:
   stem=f'workflow_{kind}_{i}';out=w/(stem+'.npz')
   prefix=[sys.executable,ref/'scripts/retarget_smpl_to_humanoid_surface_vector.py'] if kind=='reference' else [r/'parallel_build/umr-native','retarget','--root',ref]
   run(prefix+['--config',cp,'--slots',fixture/'slots.npz','--out',out],stem)
   groups[kind].append(read(out))
 report['workflow']={k:summarize(groups[k],None,['qpos','smpl_scale','ground_z'],True) for k in groups};report['workflow']['cross']=summarize(groups['reference'],groups['native'],['qpos','smpl_scale','ground_z'])
 for label,xs,ys in [('reference',groups['reference'],None),('native',groups['native'],None),('cross',groups['reference'],groups['native'])]:
  pairs=list(itertools.combinations(xs,2)) if ys is None else list(itertools.product(xs,ys));metrics=[]
  for x,y in pairs:
   q,z=x['qpos'].astype(float),y['qpos'].astype(float);qa=q[:,3:7];qb=z[:,3:7];qa/=np.linalg.norm(qa,axis=1,keepdims=True);qb/=np.linalg.norm(qb,axis=1,keepdims=True)
   metrics.append(dict(root_position_max_m=float(np.max(np.linalg.norm(q[:,:3]-z[:,:3],axis=1))),joint_angle_max_rad=float(np.max(np.abs(q[:,7:]-z[:,7:]))),root_rotation_max_rad=float(np.max(2*np.arccos(np.clip(np.abs(np.sum(qa*qb,axis=1)),0,1))))))
  report['workflow'][label]['physical_maxima']={k:max(d[k] for d in metrics) for k in metrics[0]}
 report['status']='complete'
except Exception as e: report['status']='failed';report['error']=str(e);raise
finally: save()
