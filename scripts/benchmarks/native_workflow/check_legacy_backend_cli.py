"""Offline original-wrapper oracle for ordered argparse backend choices."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
for key in ('root', 'native', 'out'):
    p.add_argument('--' + key, type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
cases = [
    ['--help'], ['-h'], ['--hel'],
    ['--backend', 'native', '--help'],
    ['--backend=cpp', '--help'],
    ['--backend=cpp_core', '--help'],
    ['--backend', 'native', '--backend', 'cpp', '--help'],
    ['--backend', 'invalid', '--help'],
    ['--backend=invalid', '--help'],
    ['--backend', 'invalid', '--backend', 'cpp', '--help'],
    ['--backend=invalid', '--backend=cpp', '--help'],
    ['--backend', 'cpp', '--backend', 'invalid', '--help'],
    ['--help', '--backend', 'invalid'],
    ['--b', 'cpp', '--help'], ['--back=cpp_core', '--help'],
    ['--b=invalid', '--help'],
    ['--backend'], ['--backend='], ['--backend', '--help'],
    ['--backend', 'native', '--', '--help'],
    ['--backend', 'native', '--', '--backend', 'invalid'],
    ['--backend', 'invalid', '--', '--help'],
]
report = []
for i, argv in enumerate(cases):
    results = {}
    for label, command in (
        ('reference', [sys.executable, str(a.root / 'scripts/retarget_accelerated.py')]),
        ('native', [str(a.native), 'retarget-accelerated', '--root', str(a.root)]),
    ):
        r = subprocess.run(command + argv, cwd=a.root, capture_output=True, text=True)
        (a.out / f'{i:02d}_{label}.log').write_text(r.stdout + r.stderr)
        results[label] = r.returncode
    report.append(dict(argv=argv, codes=results,
                       success_matches=(results['reference'] == 0) == (results['native'] == 0)))
(a.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
failed = [x for x in report if not x['success_matches']]
assert not failed, failed
print(json.dumps(dict(cases=len(report), success_matches=True,
                     scope='Ordered wrapper choices and help/forwarding; diagnostic text and nonzero exit numbers differ.')))
