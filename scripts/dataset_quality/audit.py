"""Versioned, all-frame kinematic audit. No dynamics or visual-mesh guarantees."""
from pathlib import Path
import argparse,concurrent.futures,json,os,time,hashlib,traceback
import numpy as np
import mujoco
M=None
STANDARD='1.0.0'
def spans(mask,limit=100):
 idx=np.flatnonzero(mask);groups=np.split(idx,np.where(np.diff(idx)>1)[0]+1) if len(idx) else []
 return {'ranges':[[int(g[0]),int(g[-1])] for g in groups[:limit]],'range_count':len(groups),'truncated':len(groups)>limit}
def check_arrays(q,fps,ids,m):
 if q.ndim!=2 or q.shape[1]!=m.nq or len(q)<2:raise ValueError('qpos shape/frame count mismatch')
 if not np.isfinite(q).all():raise ValueError('nonfinite qpos')
 if abs(float(fps)-120)>.01:raise ValueError('unexpected source fps')
 if not np.array_equal(ids,np.arange(len(q))):raise ValueError('incomplete or reordered frame ids')
 norms=np.linalg.norm(q[:,3:7],axis=1)
 if np.any(norms<1e-6):raise ValueError('zero root quaternion')
 return float(np.max(np.abs(norms-1)))
def measure(m,q,fps):
 d=mujoco.MjData(m);g=np.array([i for i in range(m.ngeom) if m.geom_bodyid[i]>0 and (m.geom_contype[i] or m.geom_conaffinity[i])]);types=m.geom_type[g];sizes=m.geom_size[g];footgeom=np.array([any(s in m.body(int(m.geom_bodyid[i])).name.lower() for s in ['ankle','foot','toe']) for i in g]);feet=[m.body(s+'_ankle_roll_link').id for s in ['l','r']]
 floor=[];nonfoot=[];selfp=[];footpos=[];worst_pair=[];worst_sf=0;worst_gf=0;worst_ground_body='';peakself=-1.;peakground=-1.
 for i,qi in enumerate(q):
  d.qpos[:]=qi;mujoco.mj_forward(m,d);z=d.geom_xmat[g].reshape(-1,3,3)[:,2];e=np.zeros(len(g))
  for typ in np.unique(types):
   mask=types==typ;s=sizes[mask];zz=z[mask]
   if typ==6:e[mask]=(np.abs(zz)*s).sum(1)
   elif typ==3:e[mask]=s[:,0]+s[:,1]*np.abs(zz[:,2])
   elif typ==2:e[mask]=s[:,0]
   elif typ==5:e[mask]=s[:,1]*np.abs(zz[:,2])+s[:,0]*np.sqrt(np.maximum(0,1-zz[:,2]**2))
   elif typ==4:e[mask]=np.linalg.norm(s*zz,axis=1)
   elif typ==7:
    for j in np.flatnonzero(mask):
     k=m.geom_dataid[g[j]];v=m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]];e[j]=-np.min(v@z[j])
   else:raise ValueError('unsupported collision geom '+str(typ))
  low=d.geom_xpos[g,2]-e;depth=max(0.,-float(low.min()))*1000;floor.append(depth);nonfoot.append(max(0.,-float(low[~footgeom].min()))*1000)
  if depth>peakground:peakground=depth;worst_gf=i;worst_ground_body=m.body(int(m.geom_bodyid[g[np.argmin(low)]])).name
  contacts=[c for c in d.contact if m.geom_bodyid[c.geom1]>0 and m.geom_bodyid[c.geom2]>0 and c.dist<0]
  c=min(contacts,key=lambda c:c.dist) if contacts else None;depth=-float(c.dist)*1000 if c is not None else 0.;selfp.append(depth)
  if depth>peakself:peakself=depth;worst_sf=i;worst_pair=[m.body(int(m.geom_bodyid[k])).name for k in [c.geom1,c.geom2]] if c is not None else []
  footpos.append(d.xpos[feet].copy())
 ground=np.array(floor);sp=np.array(selfp);nf=np.array(nonfoot);jids=[j for j in range(m.njnt) if m.jnt_type[j]==3];adr=[m.jnt_qposadr[j] for j in jids];angles=q[:,adr];steps=np.degrees(np.abs(np.diff(angles,axis=0)));fi,ji=np.unravel_index(steps.argmax(),steps.shape);quat=q[:,3:7]/np.linalg.norm(q[:,3:7],axis=1,keepdims=True);root=np.degrees(2*np.arccos(np.clip(np.abs((quat[1:]*quat[:-1]).sum(1)),0,1)));limits=max([0.]+[max(float((m.jnt_range[j,0]-q[:,m.jnt_qposadr[j]]).max()),float((q[:,m.jnt_qposadr[j]]-m.jnt_range[j,1]).max())) for j in jids if m.jnt_limited[j]])
 vel=np.diff(angles,axis=0)*fps;acc=np.diff(vel,axis=0)*fps;pos=np.array(footpos);fv=np.linalg.norm(np.diff(pos,axis=0),axis=-1)*fps;rootvel=np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1)*fps
 out=dict(frames=len(q),duration_s=len(q)/fps,self_max_mm=float(sp.max()),self_positive_frames=int((sp>.1).sum()),self_over1mm_frames=int((sp>1).sum()),self_over5mm_frames=int((sp>5).sum()),self_worst_frame=worst_sf,self_worst_pair=worst_pair,ground_max_mm=float(ground.max()),ground_over10mm_frames=int((ground>10).sum()),ground_worst_frame=worst_gf,ground_worst_body=worst_ground_body,nonfoot_ground_max_mm=float(nf.max()),joint_step_max_deg=float(steps.max()),joint_step_frame=int(fi+1),joint_step_name=m.joint(jids[ji]).name,root_step_max_deg=float(root.max()),root_step_frame=int(root.argmax()+1),joint_limit_violation_rad=float(limits),joint_velocity_max_rad_s=float(np.abs(vel).max()),joint_acceleration_max_rad_s2=float(np.abs(acc).max()),start_joint_velocity_max_rad_s=float(np.abs(vel[:min(6,len(vel))]).max()),end_joint_velocity_max_rad_s=float(np.abs(vel[-6:]).max()),end_root_velocity_m_s=float(rootvel[-6:].max()),foot_speed_max_m_s=float(fv.max()))
 out['ground_gate_pass']=bool(ground.max()<=20 and (ground>10).sum()/fps<=.2+1e-8 and (ground>10).mean()<=.05);out['self_gate_pass']=bool(sp.max()<=5)
 out['events']={'self_over5mm':spans(sp>5),'ground_over10mm':spans(ground>10),'joint_step_over30deg':spans(np.r_[False,(steps>30).any(1)]),'root_step_over30deg':spans(np.r_[False,root>30])}
 out['flags']=[]
 for flag,hit in [('self_collision_detected',sp.max()>.1),('self_collision_over5mm',sp.max()>5),('ground_penetration',not out['ground_gate_pass']),('nonfoot_ground_over10mm',nf.max()>10),('joint_jump',steps.max()>30),('root_jump',root.max()>30),('joint_limit_violation',limits>1e-4),('moving_clip_end',out['end_joint_velocity_max_rad_s']>.5 or out['end_root_velocity_m_s']>.05)]:
  if hit:out['flags'].append(flag)
 return out

def run(job):
 global M
 base=dict(source_key=job['source_key'],batch=job['batch'],category=job['category'],standard_version=STANDARD,crossleg_excluded=job['crossleg_excluded'],scene_decision=job['scene_decision'])
 try:
  if M is None:M=mujoco.MjModel.from_xml_path(os.environ['QA_ROBOT_XML'])
  p=Path(job['input']);data=p.read_bytes();sha=hashlib.sha256(data).hexdigest()
  # Recovery inputs are trusted outputs of our own solver and contain object-typed joint names.
  with np.load(p,allow_pickle=(job['batch']=='recovered')) as z:
   q=z['qpos'];fps=float(z['fps'].reshape(-1)[0]);ids=z['frame_ids'];err=check_arrays(q,fps,ids,M)
   names=z['joint_names'] if 'joint_names' in z else z['robot_joint_names'];expected=[M.joint(j).name for j in range(M.njnt) if 'joint_names' in z or M.jnt_type[j]==3]
   if list(names)!=expected:raise ValueError('joint name/order mismatch')
   if len(q)!=job['frames']:raise ValueError('expected frames mismatch')
   if 'archive_member' in z and str(z['archive_member'])!=job['source_key']:raise ValueError('source key mismatch')
  metrics=measure(M,q,120.);metrics['quaternion_norm_max_error']=err
  if err>1e-3:metrics['flags'].append('quaternion_not_unit')
  return dict(base,status='measured',input_sha256=sha,metrics=metrics,not_assessed=['visual_mesh_intersection','source_pose_fidelity','support_slip_contact_truth','dynamic_trackability','torque_limits','com_support_stability','50hz_resampling_quality','mirror_semantics'])
 except Exception as e:return dict(base,status='audit_error',error=repr(e),traceback=traceback.format_exc())

def main():
 p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);p.add_argument('--xml',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=16);a=p.parse_args();os.environ['QA_ROBOT_XML']=a.xml;out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);jobs=json.loads(Path(a.jobs).read_text());done=set()
 model=mujoco.MjModel.from_xml_path(a.xml);buf=np.empty(mujoco.mj_sizeModel(model),dtype=np.uint8);mujoco.mj_saveModel(model,None,buf)
 fp=dict(standard_version=STANDARD,jobs_sha256=hashlib.sha256(Path(a.jobs).read_bytes()).hexdigest(),audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),compiled_model_sha256=hashlib.sha256(buf.tobytes()).hexdigest(),mujoco_version=mujoco.__version__)
 meta=out.with_suffix('.fingerprint.json')
 if meta.exists() and json.loads(meta.read_text())!=fp:raise RuntimeError('Audit cache fingerprint differs; use a new output path')
 meta.write_text(json.dumps(fp,indent=2))
 if out.exists():
  cache={json.loads(line)['source_key']:json.loads(line) for line in out.read_text().splitlines()}
  for j in jobs:
   r=cache.get(j['source_key'])
   if r:
    if r.get('input_sha256') and hashlib.sha256(Path(j['input']).read_bytes()).hexdigest()!=r['input_sha256']:raise RuntimeError('Cached input changed: '+j['source_key'])
    done.add(j['source_key'])
 pending=[j for j in jobs if j['source_key'] not in done];start=time.time()
 with concurrent.futures.ProcessPoolExecutor(a.workers) as pool,out.open('a',buffering=1) as f:
  for i,r in enumerate(pool.map(run,pending,chunksize=4),1):
   f.write(json.dumps(r,ensure_ascii=False)+'\n')
   if i%100==0:print(json.dumps({'done':len(done)+i,'total':len(jobs),'elapsed_s':time.time()-start}),flush=True)
 rows=[json.loads(l) for l in out.read_text().splitlines()];assert len(rows)==len(jobs) and len({r['source_key'] for r in rows})==len(jobs)
 out.with_suffix('.complete.json').write_text(json.dumps({'total':len(rows),'errors':sum(r['status']!='measured' for r in rows),'standard_version':STANDARD}))
if __name__=='__main__':main()
