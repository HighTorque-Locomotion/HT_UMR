"""Benchmark static, complete native pipelines; Python is offline validation only.

Every timed trial starts a new native process and includes initialization, original
source calculation, retargeting, save and cleanup. Rendering and fixed BVH conversion
are excluded. Warmup primes libraries/file caches, not a persistent measured process.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import re
import statistics
import time

from measure_parallel_backends import (
    artifact_hash, benchmark_environment, compare_output, publish_json,
    runtime_hashes, sha256, validate_jobs,
)
from measure_production_parallel import audit_source_batches, run_owned


def independent_config(base, case):
    config = copy.deepcopy(base)
    batch = config.setdefault('batch', {})
    for key in ('source_executor', 'max_inflight_tasks', 'cache_budget_bytes',
                'cache_reservation_bytes', 'persistent_workers',
                'normal_jacobian_cubin', 'normal_jacobian_device', 'gpu_batch_size',
                'gpu_batch_wait_us', 'gpu_streams'):
        batch.pop(key, None)
    batch.update(execution_architecture='independent', cpu_executor=case['executor'],
                 workers=case['workers'], reference_source_cache=False,
                 skip_existing=False, normal_jacobian_backend='cpu', retarget_cpu_threads=1)
    retarget = config.setdefault('retarget', {})
    for key in ('source_feature_cache_format', 'source_feature_cache_root',
                'source_feature_workers_per_gpu', 'source_feature_cache',
                'reference_source_cache_output'):
        retarget.pop(key, None)
    retarget['decoupled_source_preprocess'] = False
    # Full trajectories and the original source device/batch are never modified.
    return config


def validate_cases(cases, baseline):
    if not isinstance(cases, list) or not cases:
        raise ValueError('At least one independent pipeline case is required')
    names = []
    for case in cases:
        if (not isinstance(case, dict)
                or not isinstance(case.get('name'), str)
                or not re.fullmatch(r'[A-Za-z0-9_-]+', case['name'])
                or case.get('executor') not in ('process', 'thread')
                or type(case.get('workers')) is not int or case['workers'] < 1):
            raise ValueError(f'Invalid independent case: {case!r}')
        names.append(case['name'])
    if len(names) != len(set(names)) or baseline not in names:
        raise ValueError('Unique case names and an existing baseline are required')


def audit_ownership(observed, case, expected_motions):
    """Require a static contiguous manifest and exact-once ownership, not just outputs."""
    errors = []
    count = len(expected_motions)
    workers = case['workers']
    if observed.get('execution_architecture') != 'independent':
        errors.append('Wrong execution architecture')
    if observed.get('cpu_executor') != case['executor']:
        errors.append('Wrong executor')
    if observed.get('workers') != workers:
        errors.append('Wrong effective worker count')
    if observed.get('source_feature_feeders') != 0 or observed.get('decoupled_source_preprocess') is not False:
        errors.append('Shared source stage remains enabled or unreported')
    if observed.get('gpu_normal_jacobian'):
        errors.append('Shared GPU normal backend is active')
    assignments = observed.get('worker_results')
    results = observed.get('results')
    if not isinstance(assignments, list) or len(assignments) != workers:
        errors.append('Missing static assignment manifest')
        return {'exact': False, 'errors': errors}
    if not isinstance(results, list) or len(results) != count:
        errors.append('Missing or extra result records')
        return {'exact': False, 'errors': errors}
    owners = {}
    cursor = 1
    for worker, assignment in enumerate(assignments):
        size = count // workers + (worker < count % workers)
        expected_ids = list(range(cursor, cursor + size))
        cursor += size
        if assignment.get('worker_id') != worker or assignment.get('task_ids') != expected_ids:
            errors.append(f'Worker {worker}: assignment is not contiguous count-balanced')
        for order, identity in enumerate(expected_ids):
            owners[identity] = (worker, order)
    seen = set()
    motions = []
    worker_identities = {}
    for result in results:
        identity = result.get('task_id')
        if type(identity) is not int or identity not in owners or identity in seen:
            errors.append('Missing, duplicate or unexpected task ID')
        else:
            seen.add(identity)
            owner = (result.get('worker_id'), result.get('worker_task_order'))
            if owner != owners[identity]:
                errors.append(f'Task {identity}: worker ownership/order differs')
        identities = result.get('worker_identity', [])
        match = (re.fullmatch(r'\[PipelineWorker\] pid=([0-9]+) thread=(\S+) task=([0-9]+) start', identities[0])
                 if isinstance(identities, list) and len(identities) == 1 and isinstance(identities[0], str) else None)
        if not match or int(match[3]) != identity:
            errors.append(f'Task {identity}: missing or wrong actual pipeline execution identity')
        else:
            pid, tid = int(match[1]), match[2]
            parent_pid = result.get('supervisor_pid')
            if (type(parent_pid) is not int or pid < 1
                    or (case['executor'] == 'thread' and pid != parent_pid)
                    or (case['executor'] == 'process' and pid == parent_pid)):
                errors.append(f'Task {identity}: pipeline execution process differs from contract')
            worker = result.get('worker_id')
            previous = worker_identities.setdefault(worker, (pid, tid))
            if previous != (pid, tid):
                errors.append(f'Worker {worker}: successful tasks changed persistent execution identity')
        if result.get('status') != 'ok':
            errors.append(f'Task {identity}: not a successful newly executed result')
        motion = result.get('motion')
        if isinstance(motion, str):
            motions.append(str(Path(motion).resolve()))
        else:
            errors.append('Missing motion path')
    if len(set(worker_identities.values())) != len(worker_identities):
        errors.append('Independent workers share one execution identity')
    if sorted(motions) != sorted(str(Path(path).resolve()) for path in expected_motions):
        errors.append('Executed motion coverage differs')
    return {'exact': not errors, 'errors': errors, 'assignments': assignments,
            'minimum_tasks_per_worker': count // workers if workers else 0}


def trial(args, case, directory, jobs, base):
    directory.mkdir()
    config = independent_config(base, case)
    config_path = directory / 'batch.json'
    publish_json(config_path, config)
    robot_path = directory / 'robot_config.json'
    publish_json(robot_path, independent_config(json.loads((args.work / 'robot_config.json').read_text()), case))
    result_root = directory / 'output'
    command = [args.native, 'batch', '--root', args.root,
               '--config', robot_path, '--batch-config', config_path,
               '--motion-inventory', args.work / 'motion_inventory.json', '--output-root', result_root]
    with (directory / 'run.log').open('w') as output:
        start = time.perf_counter()
        try:
            code, failure = run_owned(command, output, args.timeout)
        except BaseException as error:
            publish_json(directory / 'interrupted.json', {
                'exact': False, 'timing_valid': False, 'error': repr(error),
                'seconds': time.perf_counter() - start})
            raise
        elapsed = time.perf_counter() - start
    outputs = {job['id']: result_root / job['production_output'] for job in jobs}
    output_set_exact = set(result_root.rglob('*.npz')) == set(outputs.values())
    parity = {}
    for job in jobs:
        try:
            parity[job['id']] = compare_output(job['golden'], outputs[job['id']])
        except Exception as error:
            parity[job['id']] = {'exact': False, 'error': repr(error)}
    summary = result_root / args.robot / 'batch_summary.json'
    try:
        observed = json.loads(summary.read_text())
    except (OSError, ValueError):
        observed = {}
    ownership = audit_ownership(observed, case, [job['source_motion'] for job in jobs])
    try:
        assignment_manifest = json.loads((summary.parent / 'pipeline_assignments.json').read_text())
        actual_assignments = [{key: row[key] for key in ('worker_id', 'task_ids', 'motions')}
                              for row in observed['worker_results']]
        assignment_exact = (assignment_manifest.get('policy') == 'static_contiguous_equal_count'
                            and assignment_manifest.get('requested_workers') == case['workers']
                            and assignment_manifest.get('workers') == actual_assignments)
    except (OSError, ValueError, KeyError, TypeError):
        assignment_manifest, assignment_exact = {}, False
    source_audit = audit_source_batches(
        observed, {job['source_motion']: job['frames'] for job in jobs},
        args.source_batch_size, args.source_batch_max,
        device=args.source_device, base_batch=args.source_base_batch)
    exact = (code == 0 and assignment_exact and output_set_exact and ownership['exact'] and source_audit['exact']
             and all(item['exact'] and len(item.get('fields', {})) == 12 for item in parity.values()))
    return {'seconds': elapsed, 'code': code, 'failure': failure, 'exact': exact,
            'timing_valid': exact, 'parity': parity, 'output_set_exact': output_set_exact,
            'ownership': ownership, 'assignment_manifest_exact': assignment_exact,
            'assignment_manifest': assignment_manifest, 'source_batch_audit': source_audit,
            'production_summary': observed,
            'frames_per_second': sum(job['frames'] for job in jobs) / elapsed,
            'amortized_ms_per_frame': elapsed * 1000 / sum(job['frames'] for job in jobs)}


def load_workload(args, workload_validator=validate_jobs):
    data = json.loads((args.work / 'golden_manifest.json').read_text())
    jobs = copy.deepcopy(data['jobs'])
    if not jobs or sha256(data['source_manifest']) != data['source_manifest_sha256']:
        raise ValueError('Empty or changed source workload')
    source = json.loads(Path(data['source_manifest']).read_text())
    workload_validator(source, len(jobs))
    source_by_id = {job['id']: job for job in source['jobs']}
    if len(jobs) != len({job['id'] for job in jobs}) or set(source_by_id) != {job['id'] for job in jobs}:
        raise ValueError('Production and original source workloads differ')
    artifacts = {args.work / name for name in ('golden_manifest.json', 'robot_config.json',
                                             'motion_inventory.json', 'batch_base.json')}
    artifacts.add(Path(data['source_manifest']))
    for job in jobs:
        original = source_by_id[job['id']]
        if job['frames'] != original['frames'] or sha256(job['golden']) != job['sha256']:
            raise ValueError(f'{job["id"]}: production golden/frame count changed')
        job['source_motion'] = original['input_paths']['motion']
        destination = Path(job['production_output'])
        if destination.is_absolute() or '..' in destination.parts:
            raise ValueError('Production output must be relative and contained')
        artifacts.add(Path(job['golden']))
        artifacts.update(Path(path) for path in original['input_paths'].values())
        artifacts.update(Path(original[key]) for key in ('config', 'slots', 'golden'))
        if 'source_feature_cache' in original:
            artifacts.add(Path(original['source_feature_cache']))
    if len({job['production_output'] for job in jobs}) != len(jobs):
        raise ValueError('Production output paths collide')
    for name, asset in source.get('assets', {}).items():
        path = Path(asset['path'])
        if artifact_hash(path) != asset['sha256']:
            raise ValueError(f'Frozen asset changed: {name}')
        artifacts.add(path)
    if 'oracle' in source:
        oracle = source['oracle']
        if sha256(oracle['path']) != oracle['sha256']:
            raise ValueError('Original Python oracle changed')
        artifacts.add(Path(oracle['path']))
    base = json.loads((args.work / 'batch_base.json').read_text())
    robot = json.loads((args.work / 'robot_config.json').read_text())
    source_config = dict(robot.get('retarget', {}), **base.get('retarget', {}))
    args.source_base_batch = base.get('solver', {}).get('batch_size', robot.get('solver', {}).get('batch_size', 32))
    args.source_batch_size = source_config.get('smplx_batch_size')
    args.source_batch_max = source_config.get('smplx_batch_size_max')
    if (type(args.source_batch_size) is not int or args.source_batch_size < 1
            or type(args.source_batch_max) is not int or args.source_batch_max < args.source_batch_size):
        raise ValueError('Explicit unchanged source batch size/max are required')
    return data, jobs, base, artifacts


def run(args, *, workload_validator=validate_jobs, extra_artifacts=()):
    data, jobs, base, artifacts = load_workload(args, workload_validator)
    artifacts.update(Path(path) for path in extra_artifacts)
    cases = json.loads(args.cases.read_text()) if args.cases else [
        {'name': f'{executor}_{workers}', 'executor': executor, 'workers': workers}
        for workers in (1, 8) for executor in ('process', 'thread')]
    validate_cases(cases, args.baseline)
    if args.cases:
        artifacts.add(args.cases)
    artifacts.update(Path(__file__).parent / name for name in (
        'measure_independent_pipelines.py', 'measure_production_parallel.py', 'measure_parallel_backends.py'))
    environment = benchmark_environment({'name': 'independent'})
    args.out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'accepted': False, 'cases': cases,
              'baseline': args.baseline, 'rounds': args.rounds, 'warmup': {}, 'trials': [],
              'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
              'thread_environment': {key: environment.get(key) for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'CUDA_VISIBLE_DEVICES')},
              'source': data, 'trajectory_count': len(jobs), 'frames': sum(job['frames'] for job in jobs),
              'inputs_before': {str(path): artifact_hash(path) for path in sorted(artifacts)},
              'native_before': runtime_hashes(args.native, environment),
              'source_batch_protocol': {'requested': args.source_batch_size, 'maximum': args.source_batch_max,
                                        'base': args.source_base_batch, 'device': args.source_device, 'oom_allowed': False},
              'boundary': 'Native batch process start through full pipeline export, cleanup and process exit; no rendering',
              'warmup_scope': 'Separate complete workload per case; primes system/file caches; each measured trial is a new process'}
    publish_json(args.out / 'report.json', report)
    try:
        for case in cases:
            record = trial(args, case, args.out / f'warmup-{case["name"]}', jobs, base)
            report['warmup'][case['name']] = record
            publish_json(args.out / 'report.json', report)
            if not record['exact']:
                raise RuntimeError(f'{case["name"]}: independent warmup acceptance failed')
        for index in range(args.rounds):
            # Rotate order per round; all cases still use the identical frozen manifest.
            offset = index % len(cases)
            for case in cases[offset:] + cases[:offset]:
                record = trial(args, case, args.out / f'round-{index + 1}-{case["name"]}', jobs, base)
                report['trials'].append({'case': case['name'], 'round': index + 1, **record})
                publish_json(args.out / 'report.json', report)
                if not record['exact']:
                    raise RuntimeError(f'{case["name"]}: independent trial acceptance failed')
        report['status'] = 'complete'
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = repr(error)
        raise
    finally:
        report['native_after'] = runtime_hashes(args.native, environment)
        report['inputs_after'] = {str(path): artifact_hash(path) for path in sorted(artifacts)}
        report['unchanged'] = (report['inputs_before'] == report['inputs_after']
                              and all(report['native_before'][key] == report['native_after'][key]
                                      for key in ('binary', 'libraries')))
        report['accepted'] = report['status'] == 'complete' and report['unchanged']
        baseline = {row['round']: row['seconds'] for row in report['trials']
                    if row['case'] == args.baseline and row['exact']}
        report['summary'] = {}
        if report['accepted']:
            for case in cases:
                rows = [row for row in report['trials'] if row['case'] == case['name']]
                if not rows:
                    continue
                values = [row['seconds'] for row in rows]
                ratios = [baseline[row['round']] / row['seconds'] for row in rows]
                report['summary'][case['name']] = {
                    'samples': values, 'median_seconds': statistics.median(values),
                    'min_seconds': min(values), 'max_seconds': max(values),
                    'paired_ratios': ratios, 'median_paired_ratio': statistics.median(ratios)}
        publish_json(args.out / 'report.json', report)
    if not report['accepted']:
        raise RuntimeError('Inputs or runtime dependencies changed during independent benchmark')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('work', 'native', 'root', 'out'):
        parser.add_argument(f'--{option}', required=True, type=lambda value: Path(value).resolve())
    parser.add_argument('--cases', type=lambda value: Path(value).resolve())
    parser.add_argument('--baseline', default='process_1')
    parser.add_argument('--robot', default='unitree_g1')
    parser.add_argument('--source-device', default='cuda:0', help='Expected audit value, never a source override')
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--timeout', type=float, default=1200)
    args = parser.parse_args()
    if args.rounds < 0 or args.timeout <= 0:
        parser.error('Nonnegative rounds and positive timeout required')
    run(args)


if __name__ == '__main__':
    main()
