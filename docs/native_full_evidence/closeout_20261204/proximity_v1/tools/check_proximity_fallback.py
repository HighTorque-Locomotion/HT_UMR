"""Bounded CPU-only proximity/fallback audit against installed frozen Trimesh.

Faults are injected only in child processes. This records behavioral differences;
exit success means the experiment ran, not that parity passed.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


def install_python_fault(mode, memory_limit=32768):
    import numpy as np
    import rtree.index
    import trimesh.proximity
    stats = {'mode': mode, 'allocation_injections': 0, 'vector_error_injections': 0,
             'scalar_calls': 0, 'vector_calls': 0, 'vector_failures': [], 'original_memory_limit': getattr(trimesh.proximity, '_MEMORY_LIMIT', None)}
    original_scalar = rtree.index.Index.intersection
    def scalar(self, *args, **kwargs):
        stats['scalar_calls'] += 1
        return original_scalar(self, *args, **kwargs)
    rtree.index.Index.intersection = scalar
    if mode == 'bad_alloc':
        original_empty = np.empty
        def empty(*args, **kwargs):
            caller = inspect.currentframe().f_back
            if caller.f_code.co_name == 'intersection_v' and caller.f_globals.get('__name__') == 'rtree.index':
                stats['allocation_injections'] += 1
                raise MemoryError('controlled np.empty failure inside Rtree vector candidate allocation')
            return original_empty(*args, **kwargs)
        np.empty = empty
    elif mode == 'rtree_error':
        def vector(*args, **kwargs):
            stats['vector_error_injections'] += 1
            raise rtree.index.RTreeError('controlled vector query error')
        rtree.index.Index.intersection_v = vector
    elif mode == 'reduced_limit':
        if stats['original_memory_limit'] is None:
            raise RuntimeError('Frozen Trimesh has no candidate memory limit')
        trimesh.proximity._MEMORY_LIMIT = memory_limit
        stats['test_memory_limit'] = memory_limit
    vector_impl = rtree.index.Index.intersection_v
    def observed_vector(*args, **kwargs):
        stats['vector_calls'] += 1
        try:
            return vector_impl(*args, **kwargs)
        except BaseException as error:
            stats['vector_failures'].append({'category': type(error).__name__, 'error': str(error)})
            raise
    rtree.index.Index.intersection_v = observed_vector
    return stats


def oracle(args):
    import numpy as np
    import trimesh
    stats = install_python_fault(args.mode, args.memory_limit)
    try:
        with np.load(args.input) as source:
            mesh = trimesh.Trimesh(vertices=source['vertices'], faces=source['faces'], process=False)
            queries = source['queries']
            candidates = trimesh.proximity.nearby_faces(mesh, queries)
            points, distance, faces = trimesh.proximity.closest_point(mesh, queries)
            np.savez(args.output, vertices=mesh.vertices, faces=mesh.faces,
                     geoms=np.full(len(mesh.faces), 7, dtype=np.int64), points=points,
                     distance=distance, triangle_id=faces, normals=mesh.face_normals,
                     candidate_ids=np.concatenate(candidates),
                     candidate_counts=np.array(list(map(len, candidates)), dtype=np.int64))
        stats['success'] = True
    except BaseException as error:
        stats.update(success=False, category=type(error).__name__, error=str(error))
        raise
    finally:
        args.stats.write_text(json.dumps(stats, indent=2)+'\n')


def region_oracle(args):
    stats = install_python_fault(args.mode)
    try:
        script = args.reference_root / 'scripts/local_regions/prepare.py'
        sys.path.insert(0, str(script.parent))
        sys.argv = [str(script), '--mapping', str(args.mapping), '--mapping-report', str(args.mapping_report),
                    '--slots', str(args.slots), '--profile', str(args.profile), '--out', str(args.output)]
        runpy.run_path(str(script), run_name='__main__')
        stats['success'] = True
    except BaseException as error:
        stats.update(success=False, category=type(error).__name__, error=str(error))
        raise
    finally:
        args.stats.write_text(json.dumps(stats, indent=2)+'\n')


def exact_npz(left, right):
    import numpy as np
    result = {}
    with np.load(left, allow_pickle=True) as a, np.load(right, allow_pickle=True) as b:
        for key in sorted(set(a.files)|set(b.files)):
            if key not in a or key not in b:
                result[key] = False
                continue
            x,y=a[key],b[key]
            result[key] = bool(x.dtype==y.dtype and x.shape==y.shape and
                               (np.array_equal(x,y) if x.dtype.hasobject else x.tobytes()==y.tobytes()))
    return {'exact':all(result.values()), 'fields':result}


def run(command, directory, environment):
    start=time.monotonic()
    with (directory/'run.log').open('w') as log:
        try:
            result=subprocess.run([str(x)for x in command], env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=120)
            code=result.returncode
        except subprocess.TimeoutExpired:
            code=124
    return {'code':code,'seconds':time.monotonic()-start,'log':str(directory/'run.log')}


def audit(args):
    import numpy as np
    import trimesh,rtree.index
    args.out.mkdir(parents=True, exist_ok=False)
    environment=dict(os.environ)
    environment.pop('LD_PRELOAD',None)
    environment['CUDA_VISIBLE_DEVICES']=''
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        environment[key]='1'
    report={'scope':'CPU-only bounded synthetic candidate load and targeted failure injection; not system OOM',
            'trimesh_version':trimesh.__version__, 'trimesh_file':trimesh.__file__,
            'memory_limit':getattr(trimesh.proximity,'_MEMORY_LIMIT',None),'runs':{},'regions':{},
            'native_sha256':hashlib.sha256(args.binary.read_bytes()).hexdigest(),
            'cli_sha256':hashlib.sha256(args.native.read_bytes()).hexdigest()}
    for name,fn in [('nearby_faces',trimesh.proximity.nearby_faces),('closest_point',trimesh.proximity.closest_point),('intersection_v',rtree.index.Index.intersection_v)]:
        code=inspect.getsource(fn);(args.out/(name+'.py')).write_text(code)
        report[name+'_sha256']=hashlib.sha256(code.encode()).hexdigest()
    tracked = [Path(__file__), args.injector]
    if args.mapping:
        tracked += [args.mapping, args.mapping_report, args.slots, args.profile,
                    args.reference_root / 'scripts/local_regions/prepare.py',
                    args.reference_root / 'scripts/local_regions/clipped_surface.py']
    report['input_hashes_before'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}
    # Every query's nearest-vertex search box intersects every triangle.
    n,q=512,128
    vertices=np.tile(np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]]),(n,1))
    vertices[:,2]=np.repeat(np.arange(n)*1e-5,3)
    faces=np.arange(n*3,dtype=np.int64).reshape(-1,3)
    rng=np.random.default_rng(103)
    queries=np.column_stack([rng.uniform(-.1,.1,(q,2)),rng.uniform(.01,.1,q)])
    source=args.out/'input.npz'
    np.savez(source,vertices=vertices,faces=faces,queries=queries,
             lo=np.full(3,-np.inf),hi=np.full(3,np.inf),geom=np.array([7],np.int64))
    report['synthetic']={'faces':n,'queries':q,'expected_candidate_count':n*q,'estimated_candidate_work_bytes':n*q*400}
    for mode in ('normal','rtree_error','bad_alloc','reduced_limit'):
        for kind in ('python','native'):
            directory=args.out/f'{mode}_{kind}';directory.mkdir()
            output=directory/'output.npz'
            env=dict(environment)
            if kind=='python':
                command=[sys.executable,__file__,'oracle','--input',source,'--output',output,'--stats',directory/'stats.json','--mode',mode]
            else:
                command=[args.binary,source,output]
                if mode=='reduced_limit':command += ['--memory-limit','32768']
                elif mode!='normal':env.update(LD_PRELOAD=str(args.injector),UMR_PROXIMITY_FAULT=mode)
            result=run(command,directory,env);result['output_exists']=output.exists()
            if (directory/'stats.json').exists():result['fault_stats']=json.loads((directory/'stats.json').read_text())
            result['injection_markers']=[line for line in (directory/'run.log').read_text().splitlines()if '[FaultProbe]'in line]
            report['runs'][f'{mode}_{kind}']=result
    baseline=args.out/'normal_python/output.npz'
    for name in ('normal_native','rtree_error_python','bad_alloc_python','rtree_error_native','bad_alloc_native'):
        output=args.out/name/'output.npz'
        if baseline.exists()and output.exists():report['runs'][name]['baseline_parity']=exact_npz(baseline,output)
    # Sparse large mesh: limit24576 creates query chunks3,3,3,3,3,2,
    # while just17 total candidates remain below the cumulative guard.
    sparse = args.out/'sparse_input.npz'
    sv=np.tile(np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]]),(512,1))
    sv[:,0]+=np.repeat(np.arange(512)*4.,3)
    sq=np.column_stack([np.arange(17)*4.,np.zeros(17),np.full(17,.2)])
    np.savez(sparse,vertices=sv,faces=faces,queries=sq,lo=np.full(3,-np.inf),hi=np.full(3,np.inf),geom=np.array([7],np.int64))
    report['sparse_chunk_tail']={}
    for kind in ('python','native'):
        directory=args.out/f'sparse_{kind}';directory.mkdir();output=directory/'output.npz'
        if kind=='python':command=[sys.executable,__file__,'oracle','--input',sparse,'--output',output,'--stats',directory/'stats.json','--mode','reduced_limit','--memory-limit','24576']
        else:command=[args.binary,sparse,output,'--memory-limit','24576']
        result=run(command,directory,environment)
        if (directory/'stats.json').exists():result['fault_stats']=json.loads((directory/'stats.json').read_text())
        report['sparse_chunk_tail'][kind]=result
    if (args.out/'sparse_python/output.npz').exists()and(args.out/'sparse_native/output.npz').exists():
        report['sparse_chunk_tail']['parity']=exact_npz(args.out/'sparse_python/output.npz',args.out/'sparse_native/output.npz')
    if args.mapping:
        common=['--mapping',args.mapping,'--mapping-report',args.mapping_report,'--slots',args.slots,'--profile',args.profile]
        for mode in ('normal','rtree_error','bad_alloc'):
            for kind in ('python','native'):
                directory=args.out/f'region_{mode}_{kind}';directory.mkdir();output=directory/'prepared';env=dict(environment)
                if kind=='python':command=[sys.executable,__file__,'region-oracle','--reference-root',args.reference_root,*common,'--output',output,'--stats',directory/'stats.json','--mode',mode]
                else:
                    command=[args.native,'prepare-regions','--root',args.reference_root,*common,'--out',output]
                    if mode!='normal':env.update(LD_PRELOAD=str(args.injector),UMR_PROXIMITY_FAULT=mode)
                result=run(command,directory,env)
                result['output_files']=sorted(str(p.relative_to(output))for p in output.rglob('*')if p.is_file())if output.exists()else[]
                if (directory/'stats.json').exists():result['fault_stats']=json.loads((directory/'stats.json').read_text())
                result['injection_markers']=[line for line in (directory/'run.log').read_text().splitlines()if '[FaultProbe]'in line]
                report['regions'][f'{mode}_{kind}']=result
        baseline=args.out/'region_normal_python/prepared'
        for name in ('normal_native','rtree_error_python','bad_alloc_python','rtree_error_native','bad_alloc_native'):
            output=args.out/f'region_{name}/prepared';checks={}
            for file in ('regions.npz','constrained_slots.npz'):
                if (baseline/file).exists()and(output/file).exists():checks[file]=exact_npz(baseline/file,output/file)
            if checks:report['regions'][name]['baseline_parity']=checks
    report['native_unchanged']=report['native_sha256']==hashlib.sha256(args.binary.read_bytes()).hexdigest() and report['cli_sha256']==hashlib.sha256(args.native.read_bytes()).hexdigest()
    report['input_hashes_after'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}
    report['inputs_unchanged'] = report['input_hashes_before'] == report['input_hashes_after']
    report['recovery_parity_exact']=all(
        report['runs'][name]['code']==0 and report['runs'][name].get('baseline_parity',{}).get('exact')
        for name in ('normal_native','rtree_error_python','bad_alloc_python','rtree_error_native','bad_alloc_native'))
    report['memory_rejection_parity']=all(report['runs'][f'reduced_limit_{kind}']['code']==1 and not report['runs'][f'reduced_limit_{kind}']['output_exists'] for kind in ('python','native'))
    report['experiment_completed']=True
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    for name in ('oracle','region-oracle'):
        p=commands.add_parser(name)
        for key in ('output','stats'):p.add_argument('--'+key,required=True,type=Path)
        p.add_argument('--mode',required=True)
        if name=='oracle':
            p.add_argument('--input',required=True,type=Path)
            p.add_argument('--memory-limit',type=int,default=32768)
        else:
            for key in ('reference-root','mapping','mapping-report','slots','profile'):p.add_argument('--'+key,required=True,type=Path)
    p=commands.add_parser('audit')
    for key in ('out','binary','native','injector'):p.add_argument('--'+key,required=True,type=lambda x:Path(x).resolve())
    for key in ('reference-root','mapping','mapping-report','slots','profile'):p.add_argument('--'+key,type=lambda x:Path(x).resolve())
    args=parser.parse_args()
    {'oracle':oracle,'region-oracle':region_oracle,'audit':audit}[args.command](args)

if __name__=='__main__':main()
