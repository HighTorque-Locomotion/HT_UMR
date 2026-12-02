"""Real original/native batch failure diagnostics, using validated G1 assets.

Run on the target only after exclusive timing has finished. No numerical/timing
claim: the deliberate invalid step-limit fails the CPU retarget child. Persistent
workers are excluded because both implementations require decoupled=true for them.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

p = argparse.ArgumentParser()
for name in ('root', 'native', 'config', 'slots', 'out'):
    p.add_argument('--' + name, type=Path, required=True)
a = p.parse_args()
a.root = a.root.resolve()
a.native = a.native.resolve()
a.out = a.out.resolve()
a.out.mkdir(parents=True, exist_ok=False)
sys.path[:0] = [str(a.root / 'scripts'), str(a.root)]
import humanoid_retarget_pipeline as pipeline
import humanoid_retarget_pipeline_batch as batch_ref
from humanoid_retarget_config import robot_config

cfg = batch_ref.absolutize_retarget_config(pipeline.load_config(a.config.resolve()))
source = Path(cfg['motion']['data'])
assert source.is_file(), ('requires an existing BVH/NPZ motion', source)
inputs = a.out / 'inputs'
inputs.mkdir()
clip = inputs / source.name
clip.symlink_to(source.resolve())
slots = a.slots.resolve()
assert slots.is_file(), slots
cfg.setdefault('correspondence', {})['slots'] = str(slots)
cfg.setdefault('solver', {})['step_limit_mode'] = 'invalid'
# Validate the exact batch-selected template before allowing either subprocess to
# run. This prevents a mismatched fixture from rebuilding shared correspondence.
template = batch_ref.template_config_for_motion(cfg, clip, {'max_frames': 2})
assert pipeline.correspondence_slots_compatible(slots, template), 'fixture slots/template mismatch'
slot_hash = hashlib.sha256(slots.read_bytes()).hexdigest()
slot_mtime = slots.stat().st_mtime_ns
config = a.out / 'config.json'
config.write_text(json.dumps(pipeline._clean_config(cfg), indent=2))
robot = robot_config(cfg)['name']
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
env.pop('UMR_BATCH_PROFILE', None)
reports = []
for compact in (False, True):
    for tail in (0, 3):
        case = a.out / f'compact_{compact}_tail_{tail}'
        case.mkdir()
        output = case / 'output'
        batch = {
            'batch': {
                'motion_folder': str(inputs), 'patterns': [source.name],
                'recursive': False, 'output_root': str(output),
                'workers': 1, 'correspondence_workers': 1,
                'retarget_cpu_threads': 1, 'retarget_gpus': 'none',
                'persistent_workers': False, 'skip_existing': False,
                'keep_temp_configs': False, 'progress_bars': False,
                'compact_log': compact, 'tail_lines_on_error': tail,
            },
            'motion': {'max_frames': 2},
            'retarget': {'decoupled_source_preprocess': False, 'smplx_device': 'cpu'},
        }
        batch_file = case / 'batch.json'
        batch_file.write_text(json.dumps(batch, indent=2))
        flags = ['--config', str(config), '--batch-config', str(batch_file)]
        results = {}
        for label, command in (
            ('reference', [sys.executable, str(a.root / 'scripts/humanoid_retarget_pipeline_batch.py')]),
            ('native', [str(a.native), 'batch', '--root', str(a.root)]),
        ):
            if output.exists():
                shutil.rmtree(output)
            run = subprocess.run(command + flags, cwd=a.root, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (case / f'{label}.log').write_text(run.stdout)
            assert run.returncode == 1, (label, compact, tail, run.returncode, run.stdout[-4000:])
            # A real task failure must produce the summary; startup rejection is
            # insufficient. Both error words must survive in the parent's stdout.
            summary_file = output / robot / 'batch_summary.json'
            assert summary_file.is_file(), (label, 'no task summary', run.stdout[-4000:])
            summary = json.loads(summary_file.read_text())
            tasks = summary['results']
            assert len(tasks) == 1 and tasks[0]['status'] == 'failed', (label, tasks)
            assert tasks[0]['code'] != 0, (label, tasks)
            assert 'step_limit_mode' in run.stdout and 'invalid' in run.stdout, (label, 'lost error cause', run.stdout)
            assert 'FAILED code=' in run.stdout, (label, 'missing failure line')
            # The failure line identifies the ephemeral config even when the
            # directory was cleaned before the subprocess returned.
            configs = re.findall(r'FAILED code=\S+ temp_config=([^\r\n]+)', run.stdout)
            assert configs, (label, 'missing temporary-config witness')
            for path in configs:
                path = Path(path)
                assert any(part.startswith('humanoid_batch_configs_') for part in path.parts), path
                assert not path.exists() and not path.parent.exists(), (label, 'temporary configs retained', path)
            tails = [line for line in run.stdout.splitlines() if re.match(r'^\[BatchRetarget\].* tail> ', line)]
            if compact and tail == 3:
                assert 1 <= len(tails) <= 3, (label, compact, tail, tails)
            else:
                assert not tails, (label, compact, tail, tails)
            assert not list((output / robot).glob('*.npz')), (label, 'unexpected successful result')
            shutil.copyfile(summary_file, case / f'{label}_summary.json')
            assert slots.stat().st_mtime_ns == slot_mtime and hashlib.sha256(slots.read_bytes()).hexdigest() == slot_hash, 'shared slots changed'
            results[label] = {'failed_tasks': len(tasks), 'cause_in_parent_stdout': True,
                              'temporary_configs_removed': True, 'tail_lines': len(tails)}
        assert {k: v for k, v in results['reference'].items() if k != 'tail_lines'} == {k: v for k, v in results['native'].items() if k != 'tail_lines'}, results
        reports.append({'compact_log': compact, 'tail_lines_on_error': tail, 'results': results})
report = {'cases': reports, 'persistent': 'Excluded: persistent_workers requires decoupled_source_preprocess=true in both implementations.',
          'scope': 'Real CPU-child failure diagnostics and temporary-config cleanup; no traceback-byte or numerical/timing equivalence claim.'}
(a.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'passed': True, 'cases': len(reports)}))
