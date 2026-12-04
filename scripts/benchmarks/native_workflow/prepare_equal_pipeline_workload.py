#!/usr/bin/env python3
"""Offline equal-workload preparation: eight physical copies, eight Python goldens."""
import argparse, concurrent.futures, copy, hashlib, json, os
from pathlib import Path
import shutil, subprocess, time
import numpy as np

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('old-work','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--parallel',type=int,default=2);a=p.parse_args()
    if a.parallel not in (1,2):p.error('Preparation allows one or two concurrent original Python jobs')
    old=a.old_work.resolve();w=a.out.resolve();w.mkdir(parents=True,exist_ok=False)
    for d in ('motions','golden','configs','logs','inputs'):(w/d).mkdir()
    legacy=json.loads((old/'golden_manifest.json').read_text());source_path=Path(legacy['source_manifest']);source=json.loads(source_path.read_text())
    assert sha(source_path)==legacy['source_manifest_sha256']
    original=next(j for j in source['jobs'] if j['id']=='dance1_subject2');frozen=next(j for j in legacy['jobs'] if j['id']=='dance1_subject2')
    assert original['frames']==frozen['frames']==3945
    for k in ('motion','bvh'):assert sha(original['input_paths'][k])==original['sha256'][k]
    for asset in source['assets'].values():assert sha(asset['path'])==asset['sha256']
    assert sha(source['oracle']['path'])==source['oracle']['sha256'] and sha(frozen['golden'])==frozen['sha256']
    before={str(p):sha(p) for p in [old/'robot_config.json',old/'batch_base.json',source_path,Path(original['input_paths']['motion']),Path(original['input_paths']['bvh']),Path(frozen['golden']),Path(source['oracle']['path'])]}
    protocol={'purpose':'equal-workload-scaling','copies':8,'frames_per_copy':3945,'total_frames':31560,'original_motion':{'path':original['input_paths']['motion'],'sha256':original['sha256']['motion']},'original_bvh':{'path':original['input_paths']['bvh'],'sha256':original['sha256']['bvh']},'copy_method':'shutil.copy2; distinct inodes; byte-identical files','golden_method':'eight separate public original Python retarget invocations; no native golden'}
    robot=json.loads((old/'robot_config.json').read_text());batch=json.loads((old/'batch_base.json').read_text());batch['batch']['motion_folder']=str(w/'motions')
    write(w/'robot_config.json',robot);write(w/'batch_base.json',batch)
    template=next(iter(json.loads((old/'motion_inventory.json').read_text())['templates']))
    jobs=[];inventory={'templates':{template:{'example_motion':str(w/'motions/replica_01.npz')}},'motion_templates':[]}
    for i in range(1,9):
        name=f'replica_{i:02d}';motion=w/'motions'/f'{name}.npz';shutil.copy2(original['input_paths']['motion'],motion);assert sha(motion)==original['sha256']['motion']
        config=copy.deepcopy(robot);config['motion'].update(data=str(motion),seq_key=name)
        output=w/'golden'/f'{name}_unitree_g1.npz';config['retarget']['out']=str(output);write(w/'configs'/f'{name}.json',config)
        jobs.append({'id':name,'robot':'unitree_g1','input_paths':{'motion':str(motion),'bvh':original['input_paths']['bvh']},'config':str(w/'configs'/f'{name}.json'),'slots':original['slots'],'frames':3945,'golden':str(output)})
        inventory['motion_templates'].append({'motion':str(motion),'template':template})
    assert len({Path(j['input_paths']['motion']).stat().st_ino for j in jobs})==8
    write(w/'motion_inventory.json',inventory)
    env=dict(os.environ)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):env[key]='1'
    env['OPENBLAS_CORETYPE']='Haswell';env['CUDA_VISIBLE_DEVICES']='0'
    for key in ('UMR_BATCH_PROFILE','UMR_DEEP_PROFILE','HUMANOID_BATCH_PROGRESS','PYTHONPATH'):env.pop(key,None)
    report={'accepted':False,'replica_protocol':protocol,'input_hashes_before':before,'jobs':{},'parallel_preparation':a.parallel}
    write(w/'preparation_report.json',report)
    def prepare(job):
        command=[source['oracle']['python'],source['oracle']['path'],'--config',job['config'],'--data',job['input_paths']['motion'],'--seq-key',job['id'],'--slots',job['slots'],'--out',job['golden']]
        start=time.monotonic()
        with (w/'logs'/f"{job['id']}.log").open('w') as log:
            completed=subprocess.run(command,env=env,cwd=str(Path(source['oracle']['path']).parent.parent),stdout=log,stderr=subprocess.STDOUT,timeout=1800)
        row={'command':command,'returncode':completed.returncode,'preparation_seconds':time.monotonic()-start}
        if completed.returncode:raise RuntimeError(f"{job['id']} original Python failed; see logs")
        with np.load(frozen['golden'],allow_pickle=True) as oldgold,np.load(job['golden'],allow_pickle=True) as new:
            assert set(oldgold.files)==set(new.files) and len(new.files)==12
            fields={}
            for k in new.files:
                x,y=oldgold[k],new[k]
                if k in ('source_data','source_sequence_key','robot_xml'):continue
                exact=x.dtype==y.dtype and x.shape==y.shape and (np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes());fields[k]=bool(exact);assert exact,(job['id'],k)
            assert len(new['qpos'])==3945 and str(new['source_data'].item())==job['input_paths']['motion'] and str(new['source_sequence_key'].item())==job['id']
            xml=Path(str(new['robot_xml'].item()));assert xml.is_file()
            row.update(numeric_and_unchanged_fields=fields,metadata={k:str(new[k].item()) for k in ('source_data','source_sequence_key','robot_xml')},generated_xml_sha256=sha(xml),golden_sha256=sha(job['golden']))
        return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.parallel) as pool:
        futures={pool.submit(prepare,j):j for j in jobs}
        for future in concurrent.futures.as_completed(futures):
            job=futures[future]
            try:report['jobs'][job['id']]=future.result()
            except BaseException as error:
                report['jobs'][job['id']]={'error':repr(error)};write(w/'preparation_report.json',report);raise
            write(w/'preparation_report.json',report);print('ORACLE_ACCEPTED',job['id'],flush=True)
    for j in jobs:j['sha256']={k:sha(v) for k,v in {**j['input_paths'],'config':j['config'],'slots':j['slots'],'golden':j['golden']}.items()}
    newsource={'jobs':jobs,'oracle':source['oracle'],'assets':source['assets'],'replica_protocol':protocol,'original_source_manifest':{'path':str(source_path),'sha256':sha(source_path)}}
    write(w/'source_manifest.json',newsource)
    golden={'jobs':[{'id':j['id'],'frames':3945,'golden':j['golden'],'sha256':sha(j['golden']),'production_output':f"unitree_g1/{j['id']}_unitree_g1.npz"} for j in jobs],'source_manifest':str(w/'source_manifest.json'),'source_manifest_sha256':sha(w/'source_manifest.json'),'replica_protocol':protocol}
    write(w/'golden_manifest.json',golden)
    report['input_hashes_after']={path:sha(path) for path in before};assert report['input_hashes_after']==before
    report['accepted']=True;write(w/'preparation_report.json',report)
    finalize(w,old)
    print('WORK_READY',w,flush=True)
def finalize(w,old):
    """Complete provenance schema; never reruns or rewrites numerical outputs."""
    report=json.loads((w/'preparation_report.json').read_text())
    assert report['accepted']
    source=json.loads((w/'source_manifest.json').read_text())
    golden=json.loads((w/'golden_manifest.json').read_text())
    protocol=source['replica_protocol']
    for asset in source['assets'].values():assert sha(asset['path'])==asset['sha256']
    assert sha(source['oracle']['path'])==source['oracle']['sha256']
    for key,path in [('base_config',old/'robot_config.json'),('base_batch',old/'batch_base.json'),('preparation_script',Path(__file__).resolve())]:
        protocol[key]={'path':str(path),'sha256':sha(path)}
    (w/'inputs').mkdir(exist_ok=True)
    for job in source['jobs']:
        path=w/'inputs'/(job['id']+'.bvh')
        if not path.exists():shutil.copy2(protocol['original_bvh']['path'],path)
        assert sha(path)==protocol['original_bvh']['sha256']
        job['input_paths']['bvh']=str(path);job['sha256']['bvh']=sha(path)
        job.pop('source_feature_cache',None);job.pop('source_snapshot',None)
    assert len({Path(j['input_paths']['bvh']).stat().st_ino for j in source['jobs']})==8
    base=json.loads((old/'robot_config.json').read_text())
    for job in source['jobs']:
        actual=json.loads(Path(job['config']).read_text());expected=copy.deepcopy(base)
        expected['motion'].update(data=job['input_paths']['motion'],seq_key=job['id'])
        expected['retarget']['out']=job['golden'];assert actual==expected
    batch=json.loads((old/'batch_base.json').read_text());batch['batch']['motion_folder']=str(w/'motions')
    assert json.loads((w/'batch_base.json').read_text())==batch
    commands=[dict(id=k,**v) for k,v in sorted(report['jobs'].items())]
    write(w/'golden_commands.json',commands)
    protocol['reference_execution']={'path':str(w/'golden_commands.json'),'sha256':sha(w/'golden_commands.json')}
    write(w/'source_manifest.json',source)
    golden['replica_protocol']=protocol;golden['source_manifest_sha256']=sha(w/'source_manifest.json');write(w/'golden_manifest.json',golden)
    report['replica_protocol']=protocol;write(w/'preparation_report.json',report)
if __name__=='__main__':main()
