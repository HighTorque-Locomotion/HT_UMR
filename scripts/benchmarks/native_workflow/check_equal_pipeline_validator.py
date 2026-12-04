"""Offline replica-validator regression using real synthetic NPZ files.

No robot computation, subprocess benchmark, or oracle execution is performed.
The synthetic execution records test validation, not numerical correctness.
"""
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from measure_equal_pipelines import validate_replicas
from measure_parallel_backends import sha256, validate_jobs
from summarize_equal_scaling import summarize

FIELDS = ('qpos', 'fps', 'frame_ids', 'robot_name', 'robot_joint_names',
          'source_format', 'smpl_scale', 'ground_z', 'zero_source_finger_pose')


def write_json(path, value):
    path.write_text(json.dumps(value))


def fixture(root):
    def provenance(path):
        return dict(path=str(path), sha256=sha256(path))
    original = root / 'original.npz'
    np.savez(original, poses=np.zeros((3945, 66), np.float32), trans=np.zeros((3945, 3), np.float32))
    bvh = root / 'original.bvh'
    bvh.write_text('Synthetic provenance bytes; no BVH parser is invoked.\n')
    slots = root / 'slots.npz'
    np.savez(slots, slots=np.zeros((1, 3), np.float32))
    oracle = root / 'oracle.py'
    oracle.write_text('# Synthetic execution provenance; not executed.\n')
    prep = root / 'prepare.py'
    prep.write_text('# Synthetic fixture preparation.\n')
    base = dict(motion=dict(data=str(original), seq_key='original', start=0, end=-1, stride=1, max_frames=0),
                retarget=dict(out=str(root / 'original_result.npz'), smplx_device='cuda', smplx_batch_size=120),
                correspondence=dict(slots=str(slots)), solver=dict(damping=.01))
    basepath = root / 'base.json'; write_json(basepath, base)
    batch = root / 'batch.json'; write_json(batch, {'batch': {}})
    records_path = root / 'references.json'
    manifest = dict(jobs=[], oracle=dict(python='/synthetic/python', path=str(oracle), sha256=sha256(oracle)))
    records = []
    for index in range(8):
        ident = 'replica_' + str(index)
        motion = root / (ident + '.npz'); shutil.copyfile(original, motion)
        motion_bvh = root / (ident + '.bvh'); shutil.copyfile(bvh, motion_bvh)
        golden = root / (ident + '_result.npz')
        xml = root / (ident + '_result.floating_mjcf.xml'); xml.write_text('<mujoco/>\n')
        config = root / (ident + '.json')
        cfg = copy.deepcopy(base); cfg['motion'].update(data=str(motion), seq_key=ident); cfg['retarget']['out'] = str(golden)
        write_json(config, cfg)
        np.savez(golden, qpos=np.zeros((3945, 36), np.float32), fps=np.array([30], np.float32),
                 frame_ids=np.arange(3945, dtype=np.int32), robot_xml=np.asarray(str(xml)),
                 robot_name=np.asarray('unitree_g1'), robot_joint_names=np.asarray(['joint'], dtype=object),
                 source_data=np.asarray(str(motion)), source_sequence_key=np.asarray(ident), source_format=np.asarray('smplx_npz'),
                 smpl_scale=np.array([1], np.float32), ground_z=np.array([0], np.float32), zero_source_finger_pose=np.array([False]))
        paths = dict(motion=str(motion), bvh=str(motion_bvh), config=str(config), slots=str(slots), golden=str(golden))
        job = dict(id=ident, frames=3945, robot='unitree_g1', input_paths={k: paths[k] for k in ('motion', 'bvh')},
                   **{k: paths[k] for k in ('config', 'slots', 'golden')}, sha256={k: sha256(v) for k,v in paths.items()})
        manifest['jobs'].append(job)
        records.append(dict(id=ident, returncode=0, command=[manifest['oracle']['python'], str(oracle), '--config',str(config),
                       '--data',str(motion),'--seq-key',ident,'--slots',str(slots),'--out',str(golden)],
                       golden_sha256=sha256(golden), numeric_and_unchanged_fields=dict.fromkeys(FIELDS, True)))
    write_json(records_path, records)
    manifest['replica_protocol'] = dict(purpose='equal-workload-scaling', copies=8, frames_per_copy=3945,
        **{k: provenance(v) for k,v in dict(original_motion=original, original_bvh=bvh, base_config=basepath,
                                          base_batch=batch, preparation_script=prep, reference_execution=records_path).items()})
    return manifest


def update_reference(manifest, change=None):
    item = manifest['replica_protocol']['reference_execution']; path = Path(item['path'])
    records = json.loads(path.read_text())
    for record, job in zip(records, manifest['jobs']): record['golden_sha256'] = job['sha256']['golden']
    if change: change(records)
    write_json(path, records); item['sha256'] = sha256(path)


def mutate_array(manifest, field, value):
    job = manifest['jobs'][0]; path = Path(job['golden'])
    with np.load(path, allow_pickle=True) as data: fields = {k: data[k] for k in data.files}
    fields[field] = value
    np.savez(path, **fields); job['sha256']['golden'] = sha256(path); update_reference(manifest)


def main():
    tests = []
    def check(name, mutate=None, validator=validate_replicas, reject=True):
        with tempfile.TemporaryDirectory(prefix='umr-replica-validator-') as folder:
            manifest = fixture(Path(folder).resolve())
            if mutate: mutate(manifest)
            try: result = validator(manifest, 8)
            except (ValueError, KeyError, FileNotFoundError) as error:
                if not reject: raise
                tests.append(dict(name=name, passed=True, rejection=str(error))); return
            if reject: raise AssertionError(name + ': invalid fixture unexpectedly accepted')
            assert len(result) == 8 and len({j['output_basename'] for j in result}) == 8
            tests.append(dict(name=name, passed=True))
    check('valid_physical_replicas', reject=False)
    check('generic_duplicate_rejection', validator=validate_jobs)
    check('undeclared_duplicate_rejection', lambda m: m.pop('replica_protocol'))
    def content(m):
        j=m['jobs'][0]; p=Path(j['input_paths']['motion']); p.write_bytes(p.read_bytes()+b'tamper'); j['sha256']['motion']=sha256(p)
    check('changed_content_even_with_updated_hash', content)
    def hardlink(m):
        a,b=[Path(j['input_paths']['motion']) for j in m['jobs'][:2]]; b.unlink(); os.link(a,b)
    check('hardlink_inputs', hardlink)
    def config(m):
        j=m['jobs'][0]; p=Path(j['config']); c=json.loads(p.read_text()); c['solver']['damping']=.02; write_json(p,c); j['sha256']['config']=sha256(p)
    check('changed_numerical_config', config)
    check('wrong_source_metadata', lambda m: mutate_array(m,'source_data',np.asarray('/wrong/input.npz')))
    check('wrong_sequence_metadata', lambda m: mutate_array(m,'source_sequence_key',np.asarray('wrong')))
    check('different_numerical_output', lambda m: mutate_array(m,'qpos',np.ones((3945,36),np.float32)))
    check('reference_failure', lambda m: update_reference(m,lambda r:r[0].update(returncode=1)))
    check('reference_command_tamper', lambda m: update_reference(m,lambda r:r[0].update(command=['wrong'])))
    report = dict(accepted=True, unchanged=True, trajectory_count=8, frames=31560, trials=[])
    for round_id in range(1, 4):
        for case, wall, duration in [('process_1', 80., 10.), ('process_8', 20., 16.), ('thread_8', 40., 32.)]:
            tasks = [dict(task_id=i, motion='copy_' + str(i), wall_seconds=duration,
                          started_after_seconds=(i - 1) * 10. if case == 'process_1' else 1.) for i in range(1, 9)]
            report['trials'].append(dict(round=round_id, case=case, seconds=wall,
                exact=True, timing_valid=True, production_summary=dict(results=tasks)))
    summary = summarize(report)['summary_medians']
    assert summary['process_8']['paired_speedup'] == 4.
    assert summary['process_8']['efficiency'] == .5
    assert summary['process_8']['mean_task_slowdown'] == 1.6
    assert summary['process_8']['completion_spread_seconds'] == 0.
    assert summary['process_1']['completion_spread_seconds'] == 70.
    assert summary['thread_8']['paired_speedup'] == 2.
    assert summary['thread_8']['mean_task_slowdown'] == 3.2
    tests.append(dict(name='paired_summary_and_task_clocks', passed=True))
    check('wrong_reference_field_names', lambda m: update_reference(m,lambda r:r[0].update(numeric_and_unchanged_fields=dict.fromkeys([str(i) for i in range(9)],True))))
    print(json.dumps(dict(passed=len(tests), tests=tests),indent=2))


if __name__ == '__main__':
    main()
