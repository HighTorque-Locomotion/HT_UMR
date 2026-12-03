"""CPU-only identity-aware BONES-SEED/PiPlus combination regression, not trained correspondence."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def compare_npz(reference, actual):
    result = {}
    with np.load(reference, allow_pickle=True) as a, np.load(actual, allow_pickle=True) as b:
        assert a.files == b.files, (reference, a.files, b.files)
        for key in a.files:
            x, y = a[key], b[key]
            same = x.dtype == y.dtype and x.shape == y.shape and (np.array_equal(x, y) if x.dtype.hasobject else x.tobytes() == y.tobytes())
            result[key] = dict(exact=bool(same), shape=list(x.shape), dtype=x.dtype.str)
            if not same and x.shape == y.shape and x.dtype.kind in 'fi':
                result[key]['max_abs'] = float(np.max(np.abs(x-y)))
    return result


p = argparse.ArgumentParser()
for key in ('binary', 'root', 'soma_config', 'piplus_config', 'soma_slots', 'piplus_slots', 'shape', 'profile', 'assets', 'work'):
    p.add_argument('--' + key.replace('_', '-'), required=True)
p.add_argument('--trained-slots', help='Use genuine jointly trained slots instead of the explicit combination fixture')
a = p.parse_args()
w = Path(a.work).resolve(); w.mkdir(parents=True, exist_ok=False)
report = dict(scope='37-frame fixture; composite slots for code-path parity only; not trained A021-to-PiPlus correspondence or motion-quality evidence', accepted=False, stages={}, commands=[])
with np.load(a.shape) as z:
    report['shape'] = {k: dict(shape=list(z[k].shape), nonzero=int(np.count_nonzero(z[k])), max_abs=float(np.max(np.abs(z[k])))) for k in z.files}
assert report['shape']['identity_params']['nonzero'] > 0
assert report['shape']['scale_params']['nonzero'] > 0
with np.load(a.soma_slots) as soma, np.load(a.piplus_slots) as robot:
    data = {k: robot[k].copy() for k in robot.files}
    for key in robot.files:
        if key in soma.files and data[key].ndim and data[key].shape[0] == 2 and soma[key].shape == data[key].shape:
            if data[key].dtype.kind in 'US':
                data[key] = data[key].astype(np.result_type(data[key].dtype, soma[key].dtype))
            data[key][0] = soma[key][0]
    data['names'] = np.array(['soma_A021', 'piplus_s_40v'])
slots = w/'combination_fixture_slots.npz'; np.savez(slots, **data)
if a.trained_slots:
    slots = Path(a.trained_slots).resolve()
    report['scope'] = '37-frame identity-aware BONES-SEED/PiPlus fixture with genuinely jointly trained slots; not a production long trajectory'
    with np.load(slots) as trained:
        assert set(trained['names'].tolist()) == {'soma_A021', 'piplus_s_40v'}
config = json.loads(Path(a.piplus_config).read_text())
soma_config = json.loads(Path(a.soma_config).read_text())
config['motion'] = soma_config['motion']
config['smpl_template'] = dict(type='soma', source='motion', name='auto', use_betas=True)
config['retarget'].update(smplx_device='cpu', smplx_batch_size=7, smplx_batch_size_max=7, source_ground_align='none', stream_chunk_frames=0)
config['correspondence']['slots'] = str(slots)
config['retarget']['out'] = str(w/'unused.npz')
config_path = w/'config.json'; config_path.write_text(json.dumps(config, indent=2))
paths = [a.binary, a.soma_config, a.piplus_config, a.soma_slots, a.piplus_slots, a.shape, a.profile, config['motion']['data'], str(slots), str(config_path)]
report['provenance'] = {str(Path(path).resolve()): digest(path) for path in paths}
wrap = os.environ.get('UMR_SOMA_SMPLX_ASSETS_PATH')
if wrap:
    for filename in ('base_body.obj', 'SOMA_wrap.obj'):
        path = Path(wrap)/filename
        report['provenance'][str(path.resolve())] = digest(path)
report['oracle_scripts'] = {name: digest(Path(a.root)/'scripts/local_regions'/name) for name in ('capture.py', 'prepare.py')}
env = dict(os.environ, UMR_SOMA_ASSETS_PATH=a.assets, UMR_SOMA_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
report['environment'] = {k:env[k] for k in ('UMR_SOMA_ASSETS_PATH','UMR_SOMA_DEVICE','CUDA_VISIBLE_DEVICES','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','UMR_WARP_ROOT','UMR_WARP_SOURCES','UMR_SOMA_SMPLX_ASSETS_PATH') if k in env}

def save():
    (w/'report.json').write_text(json.dumps(report, indent=2))

def run(stage, cmd, required=True):
    print(stage, flush=True)
    started = time.monotonic()
    with (w/(stage+'.log')).open('w') as log:
        done = subprocess.run(cmd, env=env, cwd=a.root, stdout=log, stderr=subprocess.STDOUT)
    report['commands'].append(dict(stage=stage, argv=cmd, returncode=done.returncode, seconds=time.monotonic()-started))
    save()
    if done.returncode and required:
        raise RuntimeError(stage + ' failed; see retained log')
    return done.returncode

save()
for kind in ('reference','native'):
    prefix = [sys.executable,str(Path(a.root)/'scripts/local_regions/capture.py')] if kind == 'reference' else [a.binary,'capture-regions','--root',a.root]
    run('capture_'+kind,prefix+['--config',str(config_path),'--slots',str(slots),'--out',str(w/('capture_'+kind))])
arrays = compare_npz(w/'capture_reference/mapping.npz',w/'capture_native/mapping.npz')
report['stages']['capture'] = dict(arrays=arrays, report_exact=json.loads((w/'capture_reference/mapping.json').read_text()) == json.loads((w/'capture_native/mapping.json').read_text()))
save()
if not all(v['exact'] for v in arrays.values()) or not report['stages']['capture']['report_exact']:
    raise RuntimeError('capture parity failed')
prepare_codes = {}
for kind in ('reference','native'):
    prefix = [sys.executable,str(Path(a.root)/'scripts/local_regions/prepare.py')] if kind == 'reference' else [a.binary,'prepare-regions','--root',a.root]
    capture = w/('capture_'+kind)
    prepare_codes[kind] = run('prepare_'+kind,prefix+['--mapping',str(capture/'mapping.npz'),'--mapping-report',str(capture/'mapping.json'),'--slots',str(slots),'--profile',a.profile,'--out',str(w/('prepare_'+kind))], required=False)
if any(prepare_codes.values()):
    expected = 'No source slots for leftArm; check calibrated source template'
    report['stages']['prepare'] = dict(returncodes=prepare_codes, rejected=True, same_missing_region=all(code != 0 for code in prepare_codes.values()) and all(expected in (w/('prepare_'+kind+'.log')).read_text() for kind in prepare_codes))
    report['dependencies_unchanged'] = all(digest(path)==sha for path,sha in report['provenance'].items())
    save()
    raise RuntimeError('prepare rejected input; retained both implementations failure evidence')
arrays = {name:compare_npz(w/'prepare_reference'/name,w/'prepare_native'/name) for name in ('regions.npz','constrained_slots.npz')}
report['stages']['prepare'] = dict(arrays=arrays, report_exact=json.loads((w/'prepare_reference/region_audit.json').read_text()) == json.loads((w/'prepare_native/region_audit.json').read_text()))
report['dependencies_unchanged'] = all(digest(path)==sha for path,sha in report['provenance'].items())
report['accepted'] = all(v['exact'] for file in arrays.values() for v in file.values()) and report['stages']['prepare']['report_exact'] and report['dependencies_unchanged']
save(); print(json.dumps(dict(accepted=report['accepted'],work=str(w))),flush=True)
if not report['accepted']: raise RuntimeError('prepare parity failed')
