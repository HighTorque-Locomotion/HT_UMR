"""No timing workload: verify stale outputs cannot satisfy clean harness checks."""
import ast
import concurrent.futures
import json
import queue
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

here = Path(__file__).parent
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    cache = root / 'cache'
    cache.mkdir()
    sentinel = cache / 'immutable.npy'
    sentinel.write_bytes(b'cache')
    outputs = root / 'output'
    robot = outputs / 'robot'
    robot.mkdir(parents=True)
    artifact = robot / 'result.npz'
    summary = robot / 'batch_summary.json'
    log = robot / 'keep.log'
    for file in (artifact, summary, log):
        file.write_bytes(b'old')
    tree = ast.parse((here / 'measure_batch_workflow.py').read_text())
    label_loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For)
                      and ast.unparse(n.target) == 'label'
                      and ast.unparse(n.iter) == 'order')
    cleanup = [n for n in label_loop.body if isinstance(n, ast.For)
               and any(isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)
                       and x.func.attr == 'unlink' for x in ast.walk(n))]
    assert len(cleanup) == 2
    exec(compile(ast.Module(body=cleanup, type_ignores=[]), '<cleanup>', 'exec'),
         {'outputs': outputs})
    assert not artifact.exists() and not summary.exists()
    assert log.read_bytes() == b'old' and sentinel.read_bytes() == b'cache'

    # A worker reports success but publishes nothing. It must fail parity even
    # when a byte-identical artifact from the previous request existed.
    artifact.write_bytes(b'old')
    tree = ast.parse((here / 'measure_warm_batch.py').read_text())
    group = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'group')
    calls = []
    class Worker:
        def run(self, index, identity):
            assert not artifact.exists(), 'old publication reached worker'
            calls.append(identity)
            return {'job': index}
    def exact(job, index):
        Path(job['out']).read_bytes()
        return {'exact': True}
    env = dict(Path=Path, queue=queue, concurrent=concurrent, threading=threading,
               time=time, a=SimpleNamespace(clean=True), exact=exact,
               jobs=[{'out': str(artifact), 'frames': 1}])
    exec(compile(ast.Module(body=[group], type_ignores=[]), '<group>', 'exec'), env)
    try:
        env['group']([Worker()], [0], 'noop')
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('stale output accepted')
    assert calls == ['noop_0'] and sentinel.read_bytes() == b'cache'
print(json.dumps({'cases': 2, 'stale_publications_rejected': True,
                  'cache_preserved': True, 'scope': 'Synthetic correctness; no performance workload'}))
