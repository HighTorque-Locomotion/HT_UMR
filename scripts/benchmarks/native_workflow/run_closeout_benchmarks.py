"""Offline, serialized final acceptance/timing; never part of native runtime."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import psutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source-root', 'oracle-root', 'python', 'out'):
        p.add_argument('--' + key, required=True, type=Path)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--mode', choices=('acceptance', 'timing'), required=True)
    p.add_argument('--stage-timeout', type=float, default=3600)
    a = p.parse_args()
    if a.rounds < 3 or a.stage_timeout <= 0:
        p.error('At least three rounds and a positive timeout are required')
    s, r, out = a.source_root.resolve(), a.oracle_root.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent
    b = s / 'parallel_build'
    old = s / 'parallel_execution_20261203'
    frozen = old / 'final_artifacts_audit.y7dnepn0'
    cubin = frozen / 'normal_jacobian.cubin'
    work = s / 'independent_pipeline_20261203/work8'
    env = dict(os.environ)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[name] = '1'
    for name in ('UMR_BATCH_PROFILE', 'UMR_DEEP_PROFILE', 'HUMANOID_BATCH_PROGRESS'):
        env.pop(name, None)
    env['OPENBLAS_CORETYPE'] = 'Haswell'
    def cases(name, value):
        path = out / (name + '_cases.json')
        path.write_text(json.dumps(value, indent=2) + '\n')
        return path
    cpu = cases('cpu', [dict(name=f'{executor}_{workers}', executor=executor, workers=workers)
                        for executor, workers in [('process', 1), ('process', 8), ('thread', 8)]])
    repeated = cases('repeated', [dict(name=f'{executor}_2', executor=executor, workers=2)
                                  for executor in ('process', 'thread')])
    gpu = cases('gpu', [dict(name='cpu_thread_8', backend='cpu', executor='thread', workers=8),
                       dict(name='gpu_stream_1', backend='gpu', executor='thread', workers=8,
                            batch_size=8, wait_us=100, streams=1)])
    raw = json.loads((old / 'final_matrix/raw_confirm_cases.json').read_text())
    raw_cases = cases('raw', [case for case in raw if case['name'] in ('thread_8', 'gpu_8')])
    def command(script, **kwargs):
        return [str(a.python), str(scripts / script)] + [str(x) for key, value in kwargs.items()
                for x in ('--' + key.replace('_', '-'), value)]
    common = dict(work=work, native=b / 'umr-native', root=r)
    parallel = dict(binary=b / 'umr-test-parallel-retarget', cubin=cubin, root=r,
                    cases=gpu, baseline='cpu_thread_8', timeout=1200)
    if a.mode == 'acceptance':
        tasks = [
            ('worker_recovery', command(s / 'native/tests/check_pipeline_worker_recovery.py', **common,
                                       out=out / 'worker_recovery')),
            ('repeated_ownership', command('measure_independent_pipelines.py', **common,
                cases=repeated, baseline='process_2', rounds=0, out=out / 'repeated_ownership')),
            ('gpu_full32', command('measure_parallel_backends.py', **parallel,
                manifest=frozen / 'full32_manifest.json', rounds=0, out=out / 'gpu_full32')),
        ]
    else:
        tasks = [
            ('four_backends', command('measure_unified_backends.py', root=r,
                native=b / 'umr-test-unified-retarget', worker=s / 'unified_reference_worker.py',
                python=a.python, config=s / 'unified_protocol1/config.json',
                slots=s.parent / 'UMR/output/correspondence_unitree_g1_smplx_neutral_betas_c4eb7419e9/correspondence_slots_final.npz',
                acceleration_scripts=s / 'legacy_oracle', rounds=a.rounds, out=out / 'four_backends')),
            ('independent_cpu', command('measure_independent_pipelines.py', **common,
                cases=cpu, baseline='process_1', rounds=a.rounds, out=out / 'independent_cpu')),
            ('cached_cpu_gpu', command('measure_parallel_backends.py', **parallel,
                manifest=frozen / 'manifest_full_source.json', rounds=a.rounds, out=out / 'cached_cpu_gpu')),
            ('raw_cpu_gpu', command('measure_production_parallel.py',
                work=old / 'raw_production_source_thread_8', native=b / 'umr-native', root=r,
                cases=raw_cases, cubin=cubin, baseline='thread_8', rounds=a.rounds,
                timeout=1200, out=out / 'raw_cpu_gpu')),
        ]
    paths = [b / 'umr-native', b / 'umr-test-unified-retarget', b / 'umr-test-parallel-retarget', cubin]
    def hashes():
        result = {}
        for path in paths:
            with path.open('rb') as stream:
                result[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
        return result
    report = dict(mode=a.mode, affinity=sorted(os.sched_getaffinity(0)),
                  openblas_coretype=env['OPENBLAS_CORETYPE'],
                  hashes_before=hashes(), tasks=[], complete=False)
    def publish():
        tmp = out / 'orchestration.json.partial'
        tmp.write_text(json.dumps(report, indent=2) + '\n')
        tmp.replace(out / 'orchestration.json')
    publish()
    with (old / 'formal_machine.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, cmd in tasks:
            row = dict(name=name, command=cmd, started=time.time(), status='running')
            report['tasks'].append(row)
            publish()
            print(f'START {name}', flush=True)
            process = None
            def interrupted(signum, frame):
                raise InterruptedError(f'Interrupted by signal {signum}')
            previous = signal.signal(signal.SIGTERM, interrupted)
            try:
                with (out / (name + '.log')).open('w') as log:
                    process = subprocess.Popen(cmd, env=env, stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                    code = process.wait(timeout=a.stage_timeout)
                row.update(returncode=code, finished=time.time(),
                           status='passed' if code == 0 else 'failed')
            except BaseException as error:
                if process is not None:
                    # Helpers may own separate native sessions; capture the whole
                    # descendant tree before killing their leaders, not just ours.
                    try:
                        owned = psutil.Process(process.pid).children(recursive=True)
                    except psutil.NoSuchProcess:
                        owned = []
                    groups = {process.pid}
                    for child in owned:
                        try:
                            groups.add(os.getpgid(child.pid))
                        except ProcessLookupError:
                            pass
                    for group in groups - {os.getpgrp()}:
                        try:
                            os.killpg(group, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    process.wait()
                row.update(status='failed', error=repr(error), finished=time.time())
                publish()
                raise
            finally:
                signal.signal(signal.SIGTERM, previous)
            report['hashes_after'] = hashes()
            publish()
            if code or report['hashes_after'] != report['hashes_before']:
                raise RuntimeError(f'{name} failed or artifact changed; inspect {out}')
            print(f'PASS {name}', flush=True)
    report['complete'] = True
    publish()


if __name__ == '__main__':
    main()
