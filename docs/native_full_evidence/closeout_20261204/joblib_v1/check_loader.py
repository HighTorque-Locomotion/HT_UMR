"""Compare native canonical collection loading against the frozen Python loader.
Python is the test oracle/fixture writer only; production decoding is C++.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import zlib
from collections import OrderedDict

import joblib
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(a.reference / 'scripts'), str(a.reference)]
    import smpl_surface_retarget_common as original
    motions = OrderedDict([
        ('z_first', dict(pose_aa=np.zeros((3, 66), np.float64))),
        ('a_second', dict(pose_aa=np.full((3, 66), .1, np.float64),
                          trans_orig=np.full((3, 3), .2, np.float64),
                          beta=np.arange(10, dtype=np.float64),
                          gender='NEUTRAL', fps=59.94, output_up='Y',
                          human_scale=1.25, human_scale_mode='local')),
    ])
    cases = []
    def check(name, payload, key='', index=0, expect_error=False):
        path = a.output / (name + '.pkl')
        path.write_bytes(payload)
        expected_error = None
        try:
            collection, fmt = original.load_motion_collection(path)
            chosen, sequence = original.select_sequence(collection, key, index)
            expected_count = original.sequence_frame_count(sequence)
            expected = {
                'pose_aa': np.asarray(sequence['pose_aa'], dtype=np.float32),
                'trans_orig': np.asarray(sequence.get('trans_orig', np.zeros((len(sequence['pose_aa']), 3))), dtype=np.float32),
                'beta': np.asarray(sequence.get('beta', np.zeros(10)), dtype=np.float32).reshape(-1),
            }
        except Exception as exc:
            expected_error = type(exc).__name__
        target = a.output / (name + '.npz')
        command = [str(a.native), str(path), '-', str(target), 'cpu', key, str(index)]
        r = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '',
                                           'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
        if expect_error:
            assert expected_error, name
            assert r.returncode != 0, (name, r.stdout)
            # Helper has an uncaught C++ exception; assert class in diagnostic.
            assert expected_error in r.stdout, (name, expected_error, r.stdout)
        else:
            assert not expected_error, (name, expected_error)
            assert r.returncode == 0, (name, r.stdout)
            actual = np.load(target, allow_pickle=True)
            for field, value in expected.items():
                assert actual[field].dtype == value.dtype, (name, field)
                np.testing.assert_array_equal(actual[field], value, err_msg=name + ':' + field)
            meta = json.loads(Path(str(target) + '.json').read_text())
            np.testing.assert_array_equal(actual['source_sequence_key'], np.asarray(chosen))
            assert actual['source_sequence_key'].dtype == np.asarray(chosen).dtype
            expected_meta = dict(sequence_key=str(chosen), num_frames=original.sequence_frame_count(sequence), gender=str(sequence.get('gender', 'neutral')).lower(),
                fps=float(sequence.get('fps', 30)), output_up=str(sequence.get('output_up', 'z')).lower(),
                human_scale=float(sequence.get('human_scale', 1)), human_scale_mode=str(sequence.get('human_scale_mode', 'off')),
                source_format=str(sequence.get('source_format', fmt)), source_file=str(sequence.get('source_file', path)))
            assert meta == expected_meta, (name, meta, expected_meta)
        cases.append(dict(name=name, passed=True, expected_error=expected_error,
                          returncode=r.returncode, command=command))
    streams = {}
    for codec in [0, ('zlib', 3), ('gzip', 3), ('bz2', 3), ('xz', 3), ('lzma', 3)]:
        b = io.BytesIO()
        joblib.dump(motions, b, compress=codec)
        streams['joblib_' + (str(codec[0]) if isinstance(codec, tuple) else 'raw')] = b.getvalue()
    streams['pickle4'] = pickle.dumps(motions, protocol=4)
    streams['pickle5'] = pickle.dumps(motions, protocol=5)
    compressor = zlib.compressobj(wbits=9)
    streams['outer_small_window_zlib'] = compressor.compress(streams['joblib_raw']) + compressor.flush()
    streams['outer_zlib_joblib'] = zlib.compress(streams['joblib_raw'])
    streams['outer_zlib_gzip_joblib'] = zlib.compress(streams['joblib_gzip'])
    for name, payload in streams.items():
        check(name + '_key', payload, 'a_second')
        check(name + '_index', payload, index=1)
        check(name + '_default', payload)
    for i, typed_key in enumerate([42, -3, 1.5, True, None, b'bytes', np.int32(7), (), (1, 2), (1, 2.5), ('a', '中文'), (True, False), ((1, 2), (3, 4)), (None, 2), (1, 'a'), 2**63, 2**80, -(2**80), (2**80, 'x'), (2**63, -1), (1, 2**63), (True, 2**63)]):
        check('typed_key_' + str(i), pickle.dumps({typed_key: motions['a_second']}))
    for i, text in enumerate(['1.0 ', '1_000', '1e999', '-Infinity', 'nan']):
        check('numeric_string_' + str(i), pickle.dumps({'entry': dict(pose_aa=[[text] * 66] * 3)}))
    for i, text in enumerate(['0x1p0', '1__0', '1_.0']):
        check('bad_numeric_string_' + str(i), pickle.dumps({'entry': dict(pose_aa=[[text] * 66] * 3)}), expect_error=True)
    recursive = []
    recursive.append(recursive)
    check('recursive_pose', pickle.dumps({'entry': dict(pose_aa=recursive)}), expect_error=True)
    shared = [0.] * 66
    check('shared_rows', pickle.dumps({'entry': dict(pose_aa=[shared, shared, shared])}))
    for i, count in enumerate(['3', '3_0', 2.9, True, np.float64(2.9)]):
        check('valid_num_frames_' + str(i), pickle.dumps({'entry': {**motions['a_second'], 'num_frames': count}}))
    for i, count in enumerate(['3.5', float('nan'), float('inf'), None]):
        check('bad_num_frames_' + str(i), pickle.dumps({'entry': {**motions['a_second'], 'num_frames': count}}), expect_error=True)
    check('explicit_num_frames', pickle.dumps({'clip': {**motions['a_second'], 'num_frames': 2}}))
    check('list_numeric', pickle.dumps({'lists': dict(pose_aa=[[0.] * 66] * 3, beta=[1, 2])}))
    check('unselected_invalid', pickle.dumps({'invalid': None, 'valid': motions['a_second']}), key='valid')
    for name, payload, key, index in [
        ('missing_key', streams['pickle4'], 'missing', 0),
        ('negative_index', streams['pickle4'], '', -1),
        ('large_index', streams['pickle4'], '', 2),
        ('empty', pickle.dumps({}), '', 0),
        ('not_mapping', pickle.dumps([]), '', 0),
        ('canonical_pose_required', pickle.dumps({'entry': {'poses': np.zeros((3, 66))}}), '', 0),
    ]:
        check(name, payload, key, index, expect_error=True)
    report = dict(reference=str(a.reference), reference_module_sha256=hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest(), native=str(a.native), native_sha256=hashlib.sha256(a.native.read_bytes()).hexdigest(), cases=cases, passed=len(cases))
    (a.output / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'passed': len(cases), 'report': str(a.output / 'report.json')}))


if __name__ == '__main__':
    main()
