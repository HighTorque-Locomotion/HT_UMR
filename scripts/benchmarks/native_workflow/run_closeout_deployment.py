"""Offline orchestration for relocated no-Python native workflow acceptance.

Python runs only outside bwrap, to prepare allowlists and compare retained oracles.
No old evidence directory is written. All new work lives below --work.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--source-root',type=Path,required=True)
p.add_argument('--oracle-root',type=Path,required=True)
p.add_argument('--bundle',type=Path,required=True)
p.add_argument('--tools',type=Path,required=True,help='Directory containing current run_isolated_bundle.sh and check_bundle_viser.sh')
p.add_argument('--helpers',type=Path,required=True,help='Offline benchmark helper scripts')
p.add_argument('--work',type=Path,required=True)
p.add_argument('--cases',default='soma37,cold,g1,piplus,gpu8,egl,viser')
p.add_argument('--prepare-only',action='store_true')
a=p.parse_args();S=a.source_root.resolve();R=a.oracle_root.resolve();W=a.work.resolve();W.mkdir(parents=True,exist_ok=True)
plan={};env0=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')

def copy_assets(source,dest):
    if not dest.exists():shutil.copytree(source,dest,symlinks=True)

def legacy_case(name,old,argv):
    w=W/name;w.mkdir(exist_ok=True);audit=w/'audit'
    rows=[]
    for line in (S/old/'mounts.tsv').read_text().splitlines():
        if not line or line.startswith('#'):continue
        fields=line.split('\t');mode=fields[0];source=Path(fields[1]);target=fields[2] if len(fields)>2 else str(source)
        if mode=='rw':
            fresh=w/source.name
            if source.name=='payload':fresh.mkdir(exist_ok=True)
            else:copy_assets(source,fresh)
            source=fresh
        rows.append((mode,str(source),target))
    return w,audit,rows,argv


def mountfile(w,rows):
    f=w/'mounts.tsv';f.write_text(''.join('\t'.join(row)+'\n' for row in rows));return f

for name in a.cases.split(','):
    if name=='cold':
        argv=['pipeline','--root',str(R),'--config',str(S/'bundle8_cold/config.json'),'--stage','all','--skip-view','--force-build','--force-train','--force-retarget']
        w,audit,rows,argv=legacy_case(name,'bundle10_cold',argv)
        compare=[[sys.executable,str(a.helpers/'compare_artifact_tree.py'),str(S/'bundle10_cold/payload'),str(w/'payload'),str(w/'parity.json')]]
        extra={}
    elif name=='g1':
        w=W/name;audit=w/'audit'
        argv=['retarget','--root',str(R),'--config',str(S/'shared_full_config/config.json'),'--slots','/home/sunteng/HPXLoco_ht/UMR/output/correspondence_unitree_g1_smplx_neutral_betas_c4eb7419e9/correspondence_slots_final.npz','--out',str(audit/'result.npz')]
        w,audit,rows,argv=legacy_case(name,'bundle_g1_full1',argv)
        compare=[[sys.executable,str(a.helpers/'compare_npz.py'),str(S/'shared_retarget_full/reference.npz'),str(audit/'result.npz'),str(w/'parity.json')]];extra={}
    elif name=='piplus':
        w=W/name;audit=w/'audit';prepared='/home/sunteng/HPXLoco_ht/HT_UMR_cpp_integration/output/piplus_validation/prepared'
        argv=['retarget','--root',str(R),'--config',str(S/'piplus_soccer/config.json'),'--local-region-prepared',prepared,'--local-region-audit-dir',str(audit/'mapping'),'--out',str(audit/'result.npz')]
        w,audit,rows,argv=legacy_case(name,'bundle_piplus_full1',argv)
        compare=[[sys.executable,str(a.helpers/'compare_npz.py'),str(S/'piplus_soccer/trajectory_oracle_repeat/result.npz'),str(audit/'result.npz'),str(w/'parity.json')]];extra={}
    elif name=='soma37':
        w=W/name;w.mkdir(exist_ok=True);audit=w/'audit'
        fixture=S/'boneseed_piplus_real_retarget37_cpu_20261204';prepared=S/'boneseed_piplus_real_regions_wrap_cpu_20261203/prepare_reference';config=fixture/'config.json'
        cfg=json.loads(config.read_text());xml=Path(cfg['robot']['xml']);motion=Path(cfg['motion']['data']);assets=S/'assets/soma_v036';wrap=S/'assets/soma_wrap_verified/SMPLX'
        copy_assets(xml.parent,w/'robot_assets')
        rows=[('ro',str(R/'robot_configs'),str(R/'robot_configs')),('ro',str(R/'assets'),str(R/'assets')),('ro',str(config),str(config)),('ro',str(prepared),str(prepared)),('ro',str(motion),str(motion)),('ro',str(motion.parent.parent/'shapes'),str(motion.parent.parent/'shapes')),('ro',str(assets),str(assets)),('ro',str(wrap),str(wrap)),('rw',str(w/'robot_assets'),str(xml.parent))]
        rows.append(('ro',str(motion.parent.parent/'soma_assets'),str(motion.parent.parent/'soma_assets')))
        defaults=R/'humanoid_retarget_defaults.json'
        if defaults.exists():rows.append(('ro',str(defaults),str(defaults)))
        extra={'UMR_SOMA_ASSETS_PATH':str(assets),'UMR_SOMA_SMPLX_ASSETS_PATH':str(wrap),'UMR_SOMA_DEVICE':'cpu','CUDA_VISIBLE_DEVICES':''}
        argv=['retarget','--root',str(R),'--config',str(config),'--local-region-prepared',str(prepared),'--local-region-audit-dir',str(audit/'mapping'),'--out',str(audit/'result.npz')]
        compare=[[sys.executable,str(a.helpers/'compare_npz.py'),str(fixture/'reference.npz'),str(audit/'result.npz'),str(w/'parity.json')],[sys.executable,str(a.helpers/'compare_npz.py'),str(fixture/'audit_reference/mapping.npz'),str(audit/'mapping/mapping.npz'),str(w/'mapping_parity.json')]]
    elif name=='collection':
        w=W/name;w.mkdir(exist_ok=True);audit=w/'audit';fixture=S/'joblib_collection_full_build2'
        config=fixture/'config.json';cfg=json.loads(config.read_text());xml=Path(cfg['robot']['xml']);copy_assets(xml.parent,w/'robot_assets')
        slots=Path('/home/sunteng/HPXLoco_ht/UMR/output/correspondence_unitree_g1_smplx_neutral_betas_c4eb7419e9/correspondence_slots_final.npz')
        allowed=[config,fixture/'motions.pkl',R/'robot_configs',R/'assets',Path(cfg['smplx_model_dir'])/'SMPLX_NEUTRAL.npz',slots]
        binding=cfg['correspondence'].get('shared_smplx_template',{}).get('surface_binding')
        if binding:allowed.append(Path(binding))
        defaults=R/'humanoid_retarget_defaults.json'
        if defaults.exists():allowed.append(defaults)
        rows=[('ro',str(x),str(x)) for x in dict.fromkeys(allowed)]+[('rw',str(w/'robot_assets'),str(xml.parent))]
        argv=['retarget','--root',str(R),'--config',str(config),'--slots',str(slots),'--seq-index','1','--out',str(audit/'result.npz')]
        compare=[[sys.executable,str(a.helpers/'compare_npz.py'),str(fixture/'reference.npz'),str(audit/'result.npz'),str(w/'parity.json')]];extra={'CUDA_VISIBLE_DEVICES':'0'}
    elif name=='gpu8':
        w=W/name;w.mkdir(exist_ok=True);audit=w/'audit'
        fixture=S/'parallel_execution_20261203/raw_production_source_thread_8'
        original=S/'parallel_execution_20261203/final_matrix/raw_confirm/round-1-gpu_8/batch.json'
        cfg=json.loads(original.read_text())
        assert cfg['batch']['workers']==8 and cfg['batch']['cpu_executor']=='thread'
        assert cfg['batch']['source_executor']=='thread' and cfg['retarget']['source_feature_workers_per_gpu']==4
        cfg['batch']['normal_jacobian_cubin']='/opt/umr/share/umr/cuda/normal_jacobian.cubin'
        batch=w/'batch.json';batch.write_text(json.dumps(cfg,indent=2))
        robot=fixture/'robot_config.json';rc=json.loads(robot.read_text());inventory=fixture/'motion_inventory.json'
        motions=[Path(x['motion']) for x in json.loads(inventory.read_text())['motion_templates']]
        assert len(motions)==8
        xml=Path(rc['robot']['xml']);copy_assets(xml.parent,w/'robot_assets')
        allowed=[R/'robot_configs',R/'assets',robot,inventory,batch,Path(cfg['batch']['motion_folder']),Path(rc['correspondence']['slots']),Path(rc['correspondence']['shared_smplx_template']['surface_binding']),Path(rc['smplx_model_dir'])/'SMPLX_NEUTRAL.npz',*motions]
        defaults=R/'humanoid_retarget_defaults.json'
        if defaults.exists():allowed.append(defaults)
        rows=[('ro',str(x),str(x)) for x in dict.fromkeys(allowed)]
        rows.append(('rw',str(w/'robot_assets'),str(xml.parent)))
        # No golden, Python environment, development source, or external CUBIN mount.
        argv=['batch','--root',str(R),'--config',str(robot),'--batch-config',str(batch),'--motion-inventory',str(inventory),'--output-root',str(audit/'output')]
        compare=[[sys.executable,str(a.helpers/'check_isolated_gpu8.py'),'--fixture',str(fixture),'--output',str(audit/'output'),'--report',str(w/'parity.json')]]
        extra={'CUDA_VISIBLE_DEVICES':'0'}
    elif name=='egl':
        w=W/name;audit=w/'audit'
        argv=['view','--root','/project','--result',str(S/'view_workflow2/normal.npz'),'--robot-xml','/home/sunteng/HPXLoco_ht/GMR/assets/unitree_g1/g1_mocap_29dof.xml','--record-video',str(audit/'result.mp4'),'--record-width','320','--record-height','240','--end','4']
        w,audit,rows,argv=legacy_case(name,'bundle_video1',argv)
        compare=[];extra={}
    elif name=='viser':
        w=W/name;w.mkdir(exist_ok=True)
        plan[name]={'external_command':[sys.executable,str(a.helpers/'check_view_viser_capture.py'),str(a.tools/'check_bundle_viser.sh'),str(R),str(R),str(w/'suite')],'environment':{'UMR_CAPTURE_FOLDER':'1','UMR_NATIVE_BUNDLE':str(a.bundle.resolve())}}
        continue
    else:raise ValueError(name)
    mounts=mountfile(w,rows)
    for mode,source,target in rows:
        assert Path(source).exists(),(name,source)
    plan[name]={'command':['bash',str(a.tools/'run_isolated_bundle.sh'),str(a.bundle.resolve()),str(audit),str(mounts),'--',*argv],'compare':compare,'environment':extra,'mounts':rows}
(W/'suite_plan.json').write_text(json.dumps(plan,indent=2))
if a.prepare_only:
    print(json.dumps({'prepared':list(plan),'plan':str(W/'suite_plan.json')}));sys.exit(0)
assert (a.bundle/'READY').is_file(),a.bundle
binary=a.bundle/'bin/umr-native';binary_hash=hashlib.sha256(binary.read_bytes()).hexdigest()
report={'scope':'correctness only; Python offline orchestration outside isolated native runtime','bundle':str(a.bundle),'binary_sha256':binary_hash,'cases':{},'accepted':False}
(W/'report.json').write_text(json.dumps(report,indent=2))
for name,item in plan.items():
    w=W/name;env=dict(env0,**item['environment']);row={'accepted':False,'command':item.get('external_command',item.get('command'))};report['cases'][name]=row
    print('RUN',name,flush=True);started=time.monotonic()
    with (w/'orchestration.log').open('w') as log:
        done=subprocess.run(row['command'],env=env,stdout=log,stderr=subprocess.STDOUT)
        row.update(returncode=done.returncode,diagnostic_seconds=time.monotonic()-started)
        if done.returncode==0:
            for command in item.get('compare',[]):subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            if name=='soma37':
                fixture=S/'boneseed_piplus_real_retarget37_cpu_20261204'
                row['audit_json_exact']={f:json.loads((fixture/'audit_reference'/f).read_text())==json.loads((w/'audit/mapping'/f).read_text()) for f in ('mapping.json','source_binding_audit.json')}
                assert all(row['audit_json_exact'].values()),row
            if name=='piplus':
                import numpy as np
                with np.load(w/'audit/mapping/mapping.npz',allow_pickle=True) as mapping:
                    names=mapping['source_joint_names']
                    assert names.dtype.kind=='O' and names.shape==() and names.item() is None
                row['smpl_joint_names_remain_none']=True
            if name=='egl':
                movie=w/'audit/result.mp4';assert movie.stat().st_size>0
                probe=subprocess.run([str(a.bundle/'bin/ffmpeg'),'-i',str(movie),'-f','null','-'],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                (w/'decode.log').write_text(probe.stdout);assert probe.returncode==0,probe.stdout
                row['video_decodes']=True
            row['accepted']=True
    row['binary_unchanged']=hashlib.sha256(binary.read_bytes()).hexdigest()==binary_hash
    row['accepted'] &= row['binary_unchanged']
    (W/'report.json').write_text(json.dumps(report,indent=2));print(name,row['accepted'],flush=True)
report['accepted']=all(v['accepted'] for v in report['cases'].values());(W/'report.json').write_text(json.dumps(report,indent=2))
if not report['accepted']:sys.exit(1)
