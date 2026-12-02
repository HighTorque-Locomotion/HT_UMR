"""Differential offline fixtures for the native cache/storage implementation."""
from pathlib import Path
import importlib.util
import json
import subprocess
import sys
import tempfile
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
import source_feature_storage as reference
binary = Path(sys.argv[1]).resolve()

def same(a, b):
    assert list(a) == list(b), (list(a), list(b))
    for key in a:
        x, y = a[key], b[key]
        assert x.dtype == y.dtype and x.shape == y.shape, key
        assert x.flags.f_contiguous == y.flags.f_contiguous, key
        assert x.tobytes(order='A') == y.tobytes(order='A'), key

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    values = {
        'qpos': np.arange(120, dtype=np.float64).reshape(4, 30),
        'fortran': np.asfortranarray(np.arange(24, dtype=np.float32).reshape(2, 3, 4)),
        'endian': np.array([1, -7, 300], dtype='>i4'),
        'unicode中文': np.array(['G1', '髋部', ''], dtype='U5'),
        'bytes': np.array([b'hello', b'\x00\xff'], dtype='S5'),
        'empty': np.empty((0, 2), dtype=np.float64),
        'scalar': np.array(30, dtype=np.int64),
        'complex': np.array([1+2j, -3+4j]),
        'special': np.array([0, 0x8000000000000000, 0x7ff8000000000042], dtype=np.uint64).view(np.float64),
        'bool': np.array([True, False]),
        'half': np.array([1.5, -0.0], dtype=np.float16),
        'dates': np.array(['2026-12-01'], dtype='datetime64[D]'),
    }
    chunks = root / 'chunks.npycache'
    subprocess.run([str(binary.parent / 'umr-test-chunks'), str(chunks)], check=True)
    same({'positions': np.arange(10,dtype=np.float64).reshape(5,2), 'metadata': np.array([7,9],dtype=np.uint8)}, reference.load_cache(chunks))
    assert not list(root.glob('.chunks.npycache.incomplete.npycache.*'))
    same({'f':np.ascontiguousarray(np.arange(12,dtype=np.float64).reshape(2,2,3,order='F'))}, reference.load_cache(str(chunks)+'.fortran.npycache'))
    same({'zero':np.empty((2,0,3),dtype=np.float64)},reference.load_cache(str(chunks)+'.zero.npycache'))
    same({'x':np.arange(8,dtype=np.float64).reshape(4,2)},reference.load_cache(str(chunks)+'.changed.npycache'))
    generated = root / 'generated.npz'
    subprocess.run([str(binary.parent / 'umr-test-storage-generate'), str(generated)], check=True)
    generated_values = np.array([[0.,-0.,1.5],[2.,3.,4.]])
    same({'generated': generated_values, 'reverse': generated_values[:, ::-1],
          'broadcast': np.broadcast_to(generated_values[:1], generated_values.shape),
          'transpose': np.ascontiguousarray(generated_values.T)}, reference.load_cache(generated))
    inputs = []
    for kind in ['npz', 'npycache']:
        p = root / ('input.' + kind)
        reference.save_cache(p, values)
        inputs.append(p)
    compressed = root / 'compressed.npz'
    np.savez_compressed(compressed, **values)
    inputs.append(compressed)
    for i, source in enumerate(inputs):
        for kind in ['npz', 'npycache']:
            destination = root / f'output_{i}.{kind}'
            run = subprocess.run([str(binary), 'copy-cache', str(source), str(destination)], capture_output=True, text=True)
            assert run.returncode == 0, run.stderr
            same(reference.load_cache(source), reference.load_cache(destination))
    # Native readers must not publish output on malformed/truncated input.
    cache = root / 'input.npycache'
    data = cache / '00000000.npy'
    original = data.read_bytes()
    data.write_bytes(original[:20])
    run = subprocess.run([str(binary), 'copy-cache', str(cache), str(root / 'bad.npz')], capture_output=True)
    assert run.returncode == 1 and not (root / 'bad.npz').exists()
    data.write_bytes(original)
    run = subprocess.run([str(binary), 'copy-cache', str(cache), str(root / 'output_0.npycache')], capture_output=True)
    assert run.returncode == 1
    same(values, reference.load_cache(root / 'output_0.npycache'))
    # A valid cache manifest follows Python numeric equality with 1.
    manifest_path = cache / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for i, version in enumerate([1.0, True]):
        manifest['version'] = version
        manifest_path.write_text(json.dumps(manifest))
        run = subprocess.run([str(binary), 'copy-cache', str(cache), str(root / f'version{i}.npz')], capture_output=True)
        assert run.returncode == 0, run.stderr
    manifest['version'] = 1
    manifest_path.write_text(json.dumps(manifest))
    unicode_file = '٠٠٠٠٠٠٠٠.npy'
    data.rename(cache / unicode_file)
    manifest['arrays']['qpos'] = unicode_file
    manifest_path.write_text(json.dumps(manifest))
    run = subprocess.run([str(binary), 'copy-cache', str(cache), str(root / 'unicode.npz')], capture_output=True)
    assert run.returncode == 0, run.stderr
    same(reference.load_cache(cache), reference.load_cache(root / 'unicode.npz'))
    (cache / unicode_file).rename(data)
    manifest['arrays']['qpos'] = data.name
    manifest_path.write_text(json.dumps(manifest))
    import struct
    for i, header in enumerate([
        "{'descr': '<f8', 'fortran_order': False, 'shape': (1,,2), }",
        "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), } garbage",
        "{'descr': '<i3', 'fortran_order': False, 'shape': (1,), }",
        "{'descr': '<M4[garbage]', 'fortran_order': False, 'shape': (1,), }",
        "{'descr': '<f8', 'fortran_order': False, 'shape': [1], }",
    ]):
        raw = header.encode() + b'\n'
        data.write_bytes(b'\x93NUMPY\x01\x00' + struct.pack('<H',len(raw)) + raw + bytes(32))
        try:
            reference.load_cache(cache)
        except (ValueError, TypeError, SyntaxError):
            pass
        else:
            raise AssertionError('invalid fixture accepted by reference')
        run = subprocess.run([str(binary), 'copy-cache', str(cache), str(root / f'invalid{i}.npz')], capture_output=True)
        assert run.returncode == 1 and not (root / f'invalid{i}.npz').exists(), (header,run.stdout)
    data.write_bytes(original)
    import zipfile
    archive = root/'input.npz'
    damaged = bytearray(archive.read_bytes())
    with zipfile.ZipFile(archive) as z:
        info=z.infolist()[0]
    name_len,extra_len=struct.unpack_from('<HH',damaged,info.header_offset+26)
    location=info.header_offset+30+name_len+extra_len+info.compress_size-1
    damaged[location]^=1
    badzip=root/'crc.npz';badzip.write_bytes(damaged)
    run=subprocess.run([str(binary),'copy-cache',str(badzip),str(root/'crc_out.npz')],capture_output=True)
    assert run.returncode==1 and not (root/'crc_out.npz').exists()
    print('Native generated/chunk arrays exact; F-order, zero-width, shape/dtype and CRC rejection verified')
    print('6 cache round trips x 12 arrays exact; failures, version equality and invalid NPY headers covered')
