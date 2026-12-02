"""Offline ordering oracle: missing correspondence must precede result reuse.

Supply an already validated HSI/HiPHI config and its compatible result. A missing
model directory makes an attempted non-shared build fail before expensive work;
dry-run proves that the same result remains reusable. The reference repository
is copied into the output directory so runtime paths cannot write into it.
"""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
for key in ('root', 'native', 'config', 'result', 'out'):
    p.add_argument('--' + key, type=Path, required=True)
p.add_argument('--defaults', type=Path)
a = p.parse_args()
a.out = a.out.resolve()
a.out.mkdir(parents=True, exist_ok=False)
root = a.out / 'repo'
root.mkdir()
shutil.copytree(a.root / 'scripts', root / 'scripts', symlinks=True,
                ignore=shutil.ignore_patterns('__pycache__', 'vendor'))
for path in a.root.iterdir():
    if path.name not in ('scripts', 'data', 'output'):
        (root / path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
sys.path[:0] = [str(root / 'scripts'), str(root)]
import humanoid_retarget_pipeline_hsi_hoi as ref
from humanoid_retarget_pipeline import _clean_config

base = _clean_config(ref.load_hsi_hoi_config(
    a.config.resolve(), a.defaults.resolve() if a.defaults else ref.DEFAULTS_CONFIG))
base['extends'] = []
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
report = []
for shared in (False, True):
    for state in ('missing', 'incompatible'):
        for dry in (True, False):
            case = a.out / f'{shared}_{state}_{dry}'
            case.mkdir()
            cfg = copy.deepcopy(base)
            cfg['smplx_model_dir'] = str(case / 'deliberately_missing_model')
            slots = case / 'slots.npz'
            corr = cfg.setdefault('correspondence', {})
            corr.update(slots=str(slots), reuse_across_smplx_betas=shared)
            corr.pop('shared_config', None)
            if shared:
                corr.update(smpl_name='fixture_shared', shared_smplx_template={
                    'name': 'fixture_shared', 'betas': [0.] * 10})
            cfg.setdefault('retarget', {})['out'] = str(case / 'result.npz')
            config = case / 'config.json'
            config.write_text(json.dumps(cfg))
            defaults = case / 'defaults.json'
            defaults.write_text('{}')
            argv = ['--config', str(config), '--defaults', str(defaults),
                    '--stage', 'retarget', '--skip-view', '--work-dir', str(case / 'work')]
            if dry:
                argv.append('--dry-run')
            # Reuse checks require the exported motion to exist even in dry
            # mode. Prepare it first without invoking dataset/training stages.
            prepare = [x for x in argv if x != '--dry-run']
            prepare[prepare.index('--stage') + 1] = 'prepare'
            with (case / 'prepare.log').open('w') as log:
                subprocess.run([sys.executable, str(root / 'scripts/humanoid_retarget_pipeline_hsi_hoi.py'), *prepare],
                               cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            results = {}
            for label, command in (
                ('reference', [sys.executable, str(root / 'scripts/humanoid_retarget_pipeline_hsi_hoi.py')]),
                ('native', [str(a.native), 'hsi-pipeline', '--root', str(root)]),
            ):
                slots.unlink(missing_ok=True)
                if state == 'incompatible':
                    np.savez(slots, deliberately_incompatible=np.zeros(1))
                # Fresh copy avoids source-newer-than-result rejection.
                shutil.copyfile(a.result, case / 'result.npz')
                r = subprocess.run(command + argv, cwd=root, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                (case / (label + '.log')).write_text(r.stdout)
                reused = 'reuse retarget result' in r.stdout
                if not shared and dry:
                    assert r.returncode == 0 and reused, (label, case, r.stdout[-3000:])
                else:
                    assert r.returncode != 0 and not reused, (label, case, r.stdout[-3000:])
                    witness = 'shared_config' if shared else 'deliberately_missing_model'
                    assert witness in r.stdout, (label, case, 'wrong failure', r.stdout[-3000:])
                results[label] = dict(success=r.returncode == 0, reused=reused)
            assert results['reference'] == results['native']
            report.append(dict(shared=shared, slots=state, dry_run=dry, results=results))
(a.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(dict(cases=len(report), exact_control_flow=True,
                     scope='Preparation failure ordering and dry/shared branches; no new numerical or timing claim')))
