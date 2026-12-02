"""Offline timing oracle; inserts timers, never edits the frozen reference tree.

Both frame-solver calls and the full forward/backward/selection block are timed.
AST changes insert two timer assignments around that block only. Rendering is
never invoked. The local-region wrapper is loaded once, retaining original
bindings and caches without nesting adapters between requests.
"""
import ast
import json
from pathlib import Path
import runpy
import sys
import time

root, prepared, bootstrap = sys.argv[1:]
root = Path(root)
sys.path[:0] = [str(root / 'scripts'), str(root)]
import retarget_smpl_to_humanoid_surface_vector as rt

source = Path(rt.__file__).read_text()
tree = ast.parse(source, filename=rt.__file__)
main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
inserted = []
for node in main.body:
    if isinstance(node, ast.Assign):
        target = ast.unparse(node.targets[0])
        if target == '(forward_qpos_seq, forward_costs)':
            inserted.append(ast.parse('__bench_trajectory_start = __bench_clock()').body[0])
        if target == 'unfiltered_qpos_seq':
            inserted.append(ast.parse("__bench_metrics['trajectory_solve_and_selection'] = __bench_clock() - __bench_trajectory_start").body[0])
    inserted.append(node)
assert len(inserted) == len(main.body) + 2, 'Reference trajectory boundaries changed'
main.body = inserted
rt.__dict__['__bench_clock'] = time.perf_counter
rt.__dict__['__bench_metrics'] = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[main], type_ignores=[])), rt.__file__, 'exec'), rt.__dict__)
original_frame = rt.solve_frame_body_segment_qp

def timed_frame(*args, **kwargs):
    start = time.perf_counter()
    try:
        return original_frame(*args, **kwargs)
    finally:
        metrics = rt.__dict__['__bench_metrics']
        metrics['solve_frames'] = metrics.get('solve_frames', 0) + time.perf_counter() - start
        metrics['frame_calls'] = metrics.get('frame_calls', 0) + 1

rt.solve_frame_body_segment_qp = timed_frame
adapter_globals = None
if prepared != '-':
    saved_main = rt.main
    rt.main = lambda: None
    sys.argv = ['retarget', '--config', bootstrap, '--prepared', prepared,
                '--audit-dir', str(Path(bootstrap).parent / 'adapter_bootstrap'), '--backend', 'native']
    runpy.run_path(str(root / 'scripts/local_regions/retarget.py'), run_name='__main__')
    rt.main = saved_main
    adapter_globals = rt.bind_robot_slots.__globals__
print('__UMR_BENCH_READY__', flush=True)
for line in sys.stdin:
    request = json.loads(line)
    rt.__dict__['__bench_metrics'] = {}
    start = time.perf_counter()
    report = {'id': request['id'], 'code': 0}
    try:
        if adapter_globals is not None:
            audit = Path(request['extra']['local_region_audit_dir'])
            audit.mkdir(parents=True, exist_ok=False)
            adapter_globals['OUT'] = audit
        sys.argv = ['retarget', *request['argv']]
        rt.main()
    except Exception as error:
        import traceback
        traceback.print_exc()
        report.update(code=1, error=repr(error))
    report.update(seconds=time.perf_counter()-start, stages=rt.__dict__['__bench_metrics'])
    print('__UMR_BENCH_DONE__'+json.dumps(report), flush=True)
