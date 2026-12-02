"""Offline generator; frozen CPython 3.12 Unicode 15 rules, never runtime code."""
import ast
import sys
import unicodedata
from pathlib import Path
assert sys.version_info[:2] == (3, 12), sys.version
assert unicodedata.unidata_version == '15.0.0', unicodedata.unidata_version
source, destination = map(Path, sys.argv[1:])
tree = ast.parse(source.read_text())
keys = next(ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'RETARGET_SOLVER_ARGS' for t in node.targets))
(destination / 'pipeline_solver_keys.inc').write_text(''.join(f'"{key}",\n' for key in keys))
ranges = []
start = None
for code in range(0x110001):
    active = code < 0x110000 and chr(code).isalnum()
    if active and start is None:
        start = code
    elif not active and start is not None:
        ranges.append((start, code - 1))
        start = None
(destination / 'unicode_alnum.inc').write_text(''.join(f'{{{a}, {b}}},\n' for a, b in ranges))
print(dict(solver_keys=len(keys), unicode_ranges=len(ranges)))
