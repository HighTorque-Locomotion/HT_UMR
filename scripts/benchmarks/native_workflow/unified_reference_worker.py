"""Offline persistent oracle with one coarse pure-retarget timer.

Usage: worker.py FROZEN_ROOT BACKEND [ACCELERATION_SCRIPTS]
Original main reconstructs initial state on each request. Only two timer
assignments are inserted; no frame/QP instrumentation or production edits.
"""
import ast
import json
from pathlib import Path
import sys
import time

root = Path(sys.argv[1]).resolve()
backend = sys.argv[2]
sys.path[:0] = [str(root / 'scripts'), str(root)]
import retarget_smpl_to_humanoid_surface_vector as rt
if len(sys.argv) > 3:
    sys.path.insert(0, str(Path(sys.argv[3]).resolve()))
from umr_acceleration import enable
enable(rt, backend)
tree = ast.parse(Path(rt.__file__).read_text(), filename=rt.__file__)
main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
body = []
starts = ends = 0
for node in main.body:
    if isinstance(node, ast.Assign):
        target = ast.unparse(node.targets[0])
        if target == '(forward_qpos_seq, forward_costs)':
            body.extend(ast.parse('__unified_start = __unified_clock()').body)
            starts += 1
        if target == 'output_payload':
            body.extend(ast.parse("__unified_metrics['pure_seconds'] = __unified_clock() - __unified_start\nprint('__UMR_PURE__' + str(__unified_metrics['pure_seconds']), flush=True)").body)
            ends += 1
    body.append(node)
assert starts == ends == 1, 'Pinned main timing boundaries changed'
main.body = body
rt.__dict__.update(__unified_clock=time.perf_counter, __unified_metrics={})
exec(compile(ast.fix_missing_locations(ast.Module(body=[main], type_ignores=[])), rt.__file__, 'exec'), rt.__dict__)
print('__UMR_BENCH_READY__', flush=True)
for line in sys.stdin:
    request = json.loads(line)
    rt.__dict__['__unified_metrics'] = {}
    started = time.perf_counter()
    report = {'id': request['id'], 'backend': backend, 'code': 0}
    try:
        sys.argv = ['retarget', *request['argv']]
        rt.main()
    except Exception as error:
        import traceback
        traceback.print_exc()
        report.update(code=1, error=repr(error))
    report.update(seconds=time.perf_counter()-started, **rt.__dict__['__unified_metrics'])
    print('__UMR_BENCH_DONE__'+json.dumps(report), flush=True)
