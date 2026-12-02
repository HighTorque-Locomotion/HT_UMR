"""Offline Python oracle only; never a dependency of the native executable."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('config_oracle', ROOT / 'scripts/humanoid_retarget_config.py')
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)

def ordered(value):
    if isinstance(value, dict):
        return [(k, ordered(v)) for k, v in value.items()]
    if isinstance(value, list):
        return [ordered(v) for v in value]
    return (type(value).__name__, value)

binary = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    oracle.ROOT = root
    oracle.DEFAULT_CONFIG = root / 'humanoid_retarget_defaults.json'
    oracle.ROBOT_CONFIG_DIR = root / 'robot_configs'
    oracle.LEGACY_ROBOT_CONFIG_DIR = root / 'configs'
    (root / 'robot_configs').mkdir()
    fixtures = {
        'humanoid_retarget_defaults.json': {'a': {'x': 1, 'y': 2}, 'null': None, 'list': [1, False, '中']},
        'parent.json': {'a': {'y': 4}, 'p': True},
        'child.json': {'extends': ['humanoid_retarget_defaults.json', './parent.json'], 'a': {'z': 3}, 'list': []},
        'implicit.json': {'a': {'x': 5}},
        'empty.json': {},
        'robot_configs/robot.json': {'extends': './' + '../parent.json', 'robot': {'name': 'g1'}},
        'invalid.json': [],
        'badextends.json': {'extends': [4]},
        'null.json': None,
        'huge.json': {'positive': 2**130, 'negative': -(2**140), 'zero': 0, 'float': -0.0},
    }
    deep = 1
    for _ in range(40):
        deep = {'nested': deep}
    fixtures['deep.json'] = deep
    for name, data in fixtures.items():
        (root / name).write_text(json.dumps(data))
    yaml_fixtures = {
        'case.YAML': 'a: 1\ntruth: yes\nfalsehood: OFF\nquoted: "true"\nempty: null\nhex: 0xFF\noctal: 012\nfloat: 1.5\n',
        'inherit.yml': 'extends: [./parent.json]\na:\n  z: 8\n',
        'merge.yaml': 'base: &base {a: 1, b: 2}\nobj: {<<: *base, b: 3}\n',
        'bad_float.yaml': 'x: !!float nonsense\n',
        'bad_float_tail.yaml': 'x: !!float 1junk\n',
        'bad_bool.yaml': 'x: !!bool nonsense\n',
        'huge.yaml': 'huge: 1361129467683753853853498429727072845824\n',
    }
    for name, data in yaml_fixtures.items():
        (root / name).write_text(data)
    checked = 0
    for name in [*fixtures, *yaml_fixtures, 'configs/robot.json', 'missing.json']:
        path = root / name
        failure = None
        try:
            expected = oracle.load_config(path)
        except Exception as error:
            expected = None
            failure = type(error).__name__
        result = subprocess.run([str(binary), 'inspect-config', '--root', str(root), str(path)], text=True, capture_output=True)
        if expected is None:
            assert result.returncode == 1, (name, result.returncode, result.stdout)
            assert json.loads(result.stderr)["error"] == failure, (name, failure, result.stderr)
        else:
            assert result.returncode == 0, (name, result.stderr)
            assert ordered(json.loads(result.stdout)) == ordered(expected), name
        checked += 1
    print(f'{checked} config cases matched values, types, order and error categories')
