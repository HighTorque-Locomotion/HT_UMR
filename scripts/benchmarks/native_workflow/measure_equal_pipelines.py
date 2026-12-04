"""Explicit replicated-workload scaling benchmark; production code is unchanged."""
import argparse
import copy
import fcntl
import json
from pathlib import Path

import numpy as np

from measure_independent_pipelines import run
from measure_parallel_backends import sha256, validate_jobs


def invariant_config(config):
    config = copy.deepcopy(config)
    config['motion'].pop('data', None)
    config['motion'].pop('seq_key', None)
    config.get('retarget', {}).pop('out', None)
    return config


def validate_replicas(manifest, minimum):
    protocol = manifest.get('replica_protocol', {})
    if (protocol.get('purpose') != 'equal-workload-scaling'
            or protocol.get('copies') != 8 or protocol.get('frames_per_copy') != 3945
            or minimum != 8 or len(manifest.get('jobs', [])) != 8):
        raise ValueError('Expected explicitly declared eight full 3945-frame replicas')
    for key in ('original_motion', 'original_bvh', 'base_config', 'base_batch',
                'preparation_script', 'reference_execution'):
        item = protocol[key]
        if sha256(item['path']) != item['sha256']:
            raise ValueError(f'Replica provenance changed: {key}')
    base = json.loads(Path(protocol['base_config']['path']).read_text())
    records = json.loads(Path(protocol['reference_execution']['path']).read_text())
    references = {row['id']: row for row in records}
    if len(records) != 8 or len(references) != 8:
        raise ValueError('Expected eight independent original Python reference executions')
    verified, identities, inputs, basenames, slots, golden_files = [], set(), {}, set(), set(), set()
    numerical = None
    xml_hashes = set()
    for job in manifest['jobs']:
        verified_job = validate_jobs({'jobs': [job]}, 1)[0]
        if job['frames'] != 3945 or job['robot'] != 'unitree_g1' or job['id'] in identities:
            raise ValueError('Replica identity/frame count/robot differs')
        identities.add(job['id'])
        reference = references.get(job['id'], {})
        expected_command = [manifest['oracle']['python'], manifest['oracle']['path'],
                            '--config', job['config'], '--data', job['input_paths']['motion'],
                            '--seq-key', Path(job['input_paths']['motion']).stem,
                            '--slots', job['slots'], '--out', job['golden']]
        if (reference.get('returncode') != 0 or reference.get('command') != expected_command
                or reference.get('golden_sha256') != job['sha256']['golden']
                or set(reference.get('numeric_and_unchanged_fields', {})) != {
                    'qpos', 'fps', 'frame_ids', 'robot_name', 'robot_joint_names',
                    'source_format', 'smpl_scale', 'ground_z', 'zero_source_finger_pose'}
                or not all(value is True for value in reference['numeric_and_unchanged_fields'].values())):
            raise ValueError('Original Python reference execution does not match replica')
        for name in ('motion', 'bvh'):
            path = Path(job['input_paths'][name])
            original = protocol['original_' + name]
            if path.is_symlink() or path.resolve() == Path(original['path']).resolve():
                raise ValueError('Replicas must be separate physical input files')
            identity = (path.stat().st_dev, path.stat().st_ino)
            paths, inodes = inputs.setdefault(name, (set(), set()))
            if path.resolve() in paths or identity in inodes or path.stat().st_nlink != 1:
                raise ValueError('Replica input aliases another file')
            paths.add(path.resolve()); inodes.add(identity)
            if sha256(path) != original['sha256']:
                raise ValueError('Replica content differs from original')
        config = json.loads(Path(job['config']).read_text())
        if invariant_config(config) != invariant_config(base):
            raise ValueError('Replica numerical config differs from frozen base')
        slots.add((str(Path(job['slots']).resolve()), job['sha256']['slots']))
        if Path(job['slots']).resolve() != Path(base['correspondence']['slots']).resolve():
            raise ValueError('Replica correspondence model differs from frozen base')
        basename = verified_job['output_basename']
        if basename in basenames or Path(job['golden']).resolve() in golden_files:
            raise ValueError('Reference output identities collide')
        basenames.add(basename); golden_files.add(Path(job['golden']).resolve())
        with np.load(job['golden'], allow_pickle=True) as golden:
            xml_hashes.add(sha256(str(golden['robot_xml'].item())))
            if str(golden['source_data'].item()) != str(Path(job['input_paths']['motion']).resolve()):
                raise ValueError('Reference source identity does not match replica')
            if str(golden['source_sequence_key'].item()) != Path(job['input_paths']['motion']).stem:
                raise ValueError('Reference sequence identity does not match replica')
            fields = {key: golden[key].copy() for key in golden.files
                      if key not in ('source_data', 'source_sequence_key', 'robot_xml')}
            if numerical is None:
                numerical = fields
            elif any(fields[k].dtype != numerical[k].dtype or fields[k].shape != numerical[k].shape
                     or (not np.array_equal(fields[k], numerical[k]) if fields[k].dtype.hasobject
                         else fields[k].tobytes() != numerical[k].tobytes()) for k in fields):
                raise ValueError('Original Python motion results differ between replicas')
        verified.append(verified_job)
    if len(slots) != 1 or len(xml_hashes) != 1:
        raise ValueError('Replicas must use identical correspondence and robot assets')
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('work', 'native', 'root', 'out', 'cases', 'lock'):
        parser.add_argument('--' + option, required=True, type=lambda p: Path(p).resolve())
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=1200)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if args.rounds < 3 or args.timeout <= 0:
        parser.error('At least three formal rounds and a positive timeout are required')
    args.baseline, args.robot, args.source_device = 'process_1', 'unitree_g1', 'cuda:0'
    data = json.loads((args.work / 'golden_manifest.json').read_text())
    source = json.loads(Path(data['source_manifest']).read_text())
    validate_replicas(source, 8)
    protocol = source['replica_protocol']
    config = json.loads((args.work / 'robot_config.json').read_text())
    base = json.loads(Path(protocol['base_config']['path']).read_text())
    if invariant_config(config) != invariant_config(base):
        raise ValueError('Actual shared robot config differs from the original')
    batch = json.loads((args.work / 'batch_base.json').read_text())
    old_batch = json.loads(Path(protocol['base_batch']['path']).read_text())
    batch['batch'].pop('motion_folder', None); old_batch['batch'].pop('motion_folder', None)
    if batch != old_batch:
        raise ValueError('Actual batch settings differ from frozen workload')
    cases = json.loads(args.cases.read_text())
    if cases != [dict(name=name, executor=executor, workers=workers) for name, executor, workers in
                 [('process_1', 'process', 1), ('process_8', 'process', 8), ('thread_8', 'thread', 8)]]:
        raise ValueError('Expected paired 1-process / 8-process / 8-thread cases')
    # Normal diverse-workload entry must still reject the deliberately repeated motions.
    try:
        validate_jobs(source, 8)
    except ValueError as error:
        if not str(error).startswith('Duplicate '):
            raise
    else:
        raise AssertionError('Generic benchmark silently accepted duplicate motions')
    extras = [Path(__file__), *[Path(protocol[k]['path']) for k in (
        'original_motion', 'original_bvh', 'base_config', 'base_batch',
        'preparation_script', 'reference_execution')]]
    if args.validate_only:
        print(json.dumps({'accepted': True, 'replicas': 8, 'frames': 31560,
                          'generic_duplicate_rejected': True}))
        return
    with args.lock.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, workload_validator=validate_replicas, extra_artifacts=extras)


if __name__ == '__main__':
    main()
