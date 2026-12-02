"""Offline differential oracle for native imageio/FFmpeg video encoding."""
import hashlib
import json
import os
from pathlib import Path
from fractions import Fraction
import subprocess
import sys
import numpy as np
import imageio.v2 as imageio
import imageio_ffmpeg

binary, directory = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
directory.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(912)
fps_cases = [0., -0., 1., 24., 25., 30., 60., 29.97, 30000/1001, 1e-300, 1e300,
             .0000005, -.0000005, 1.0000005, -1.0000005]
fps_cases += list(rng.uniform(-1000, 1000, 100))
for fps in fps_cases:
    actual = subprocess.check_output([str(binary), repr(fps)], text=True).strip()
    assert actual == str(Fraction(fps).limit_denominator()), (fps, actual)
frames = rng.integers(0, 256, (13, 48, 64, 3), dtype=np.uint8)
np.save(directory/'frames.npy', frames)
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
reports = []
for extension in ['mp4', 'mkv', 'avi', 'wmv']:
    for fps in [30., 30000/1001]:
        prefix = directory/f'{extension}_{fps}'
        expected, actual = Path(str(prefix)+'.reference.'+extension), Path(str(prefix)+'.native.'+extension)
        with imageio.get_writer(expected, fps=fps, macro_block_size=1) as writer:
            for frame in frames:
                writer.append_data(frame)
        status = subprocess.check_output([str(binary), ffmpeg, str(directory/'frames.npy'), str(actual), repr(fps)], text=True).strip()
        assert status == '0', status
        reference_bytes, native_bytes = expected.read_bytes(), actual.read_bytes()
        # Decode with the same executable, without image-reader plugin transforms.
        def decode(path):
            return subprocess.check_output([ffmpeg, '-v', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
        repeat = Path(str(prefix)+'.repeat.'+extension)
        with imageio.get_writer(repeat, fps=fps, macro_block_size=1) as writer:
            for frame in frames:
                writer.append_data(frame)
        reference_rgb, native_rgb = decode(expected), decode(actual)
        reference_repeat_exact = reference_bytes == repeat.read_bytes()
        def stream(path):
            return subprocess.check_output([ffmpeg, '-v', 'error', '-i', str(path), '-map', '0:v:0', '-c', 'copy', '-f', 'hash', '-hash', 'sha256', '-'])
        packets_exact = stream(expected) == stream(actual)
        assert packets_exact, (extension, fps, 'encoded packets differ')
        assert reference_rgb == native_rgb, (extension, fps, 'decoded pixels differ')
        reports.append(dict(extension=extension, fps=fps, encoded_bytes_exact=reference_bytes==native_bytes,
                            decoded_bytes_exact=True, encoded_packets_exact=packets_exact, reference_repeat_bytes_exact=reference_repeat_exact, reference_sha256=hashlib.sha256(reference_bytes).hexdigest(),
                            native_sha256=hashlib.sha256(native_bytes).hexdigest()))
        print(json.dumps(reports[-1]), flush=True)
(directory/'report.json').write_text(json.dumps(dict(fraction_cases=len(fps_cases), ffmpeg=ffmpeg,
    ffmpeg_sha256=hashlib.sha256(Path(ffmpeg).read_bytes()).hexdigest(), cases=reports), indent=2))
