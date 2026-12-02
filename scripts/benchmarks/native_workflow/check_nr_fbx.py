"""Offline pinned Three.js oracle for the native raw FBX reader.

Python and Node are used only by this verification script, never the native CLI.
Run with the same Node version/platform used for the reference deployment.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(__doc__)
parser.add_argument('binary', type=Path)
parser.add_argument('repo', type=Path)
parser.add_argument('fbx', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(args.repo.resolve() / 'scripts'))
import nr_source

expected = nr_source.load_fbx_asset(args.fbx.resolve())
np.savez_compressed(args.output / 'expected.npz', **expected)
subprocess.run([str(args.binary.resolve()), str(args.fbx.resolve()),
                str(args.output / 'actual.npz')], check=True)
fields = []
with np.load(args.output / 'actual.npz', allow_pickle=True) as actual:
    assert list(expected) == actual.files, (list(expected), actual.files)
    for name, value in expected.items():
        value = np.asarray(value)
        result = actual[name]
        assert value.shape == result.shape, (name, value.shape, result.shape)
        assert value.dtype == result.dtype, (name, value.dtype, result.dtype)
        if value.dtype.hasobject:
            assert np.array_equal(value, result), name
            comparison = 'object values exact'
        else:
            assert value.tobytes() == result.tobytes(), name
            comparison = 'bytes exact'
        fields.append(dict(name=name, shape=list(value.shape),
                           dtype=str(value.dtype), comparison=comparison))
report = dict(input=str(args.fbx.resolve()),
              sha256=hashlib.sha256(args.fbx.read_bytes()).hexdigest(),
              node=subprocess.check_output(['node', '--version'], text=True).strip(),
              fields=fields, exact=True)
(args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
