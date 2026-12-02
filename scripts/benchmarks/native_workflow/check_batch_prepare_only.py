"""Offline parity for retarget-batch --prepare-source-cache-only (no solver)."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
for key in ('root', 'native', 'config', 'out'):
    p.add_argument('--' + key, type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(a.root / 'scripts'))
from source_feature_storage import load_cache

env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
plan = json.loads(subprocess.check_output([
    str(a.native), 'inspect-pipeline', '--root', str(a.root),
    '--config', str(a.config)], env=env))
reports = []
for extension in ('npz', 'npycache'):
    folder = a.out / extension
    folder.mkdir()
    result = folder / 'must_not_exist.npz'
    outputs = {}
    for label, command in (
        ('reference', [sys.executable, str(a.root / 'scripts/retarget_smpl_to_humanoid_surface_vector_batch.py')]),
        ('native', [str(a.native), 'retarget-batch', '--root', str(a.root)]),
    ):
        cache = folder / (label + '.' + extension)
        argv = list(plan['retarget_argv'])
        argv[argv.index('--out') + 1] = str(result)
        argv += ['--source-feature-cache', str(cache), '--prepare-source-cache-only']
        with (folder / (label + '.log')).open('w') as log:
            subprocess.run(command + argv, env=env, cwd=a.root, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        assert cache.exists(), (extension, label, 'cache missing')
        assert not result.exists(), (extension, label, 'ran retarget solver')
        outputs[label] = load_cache(cache)
    expected, actual = outputs['reference'], outputs['native']
    assert set(expected) == set(actual), (extension, 'cache keys')
    for key, x in expected.items():
        y = actual[key]
        assert x.shape == y.shape and x.dtype == y.dtype, (extension, key, 'schema')
        assert (np.array_equal(x, y) if x.dtype.hasobject else x.tobytes() == y.tobytes()), (extension, key, 'values')
    reports.append(dict(format=extension, fields=len(expected), exact=True,
                        result_absent=True))
(a.out / 'report.json').write_text(json.dumps(reports, indent=2) + '\n')
print(json.dumps(reports))
