# Native runtime packaging

Latest accepted bundle: [2026-12-04 closeout](../../docs/native_delivery_closeout_20261204.md)
and [eight isolated workflow cases](../../docs/native_full_evidence/closeout_20261204/deployment_v1/README.md).
These include the repaired motion-collection input and the packaged RTX4060 CUBIN.

Build `umr-native` with all required CMake features first. Packaging runs on the
pinned Linux host and uses Bash, binutils, rsync and patchelf (tested 0.14.3).
The installed program itself is the C++ ELF executable, not a shell/Python wrapper.

```sh
PATCHELF=/path/to/patchelf ./native/packaging/install_bundle.sh \
  /path/to/build/umr-native /path/to/native \
  /path/to/warp-native-root /path/to/lib_coacd.so \
  /path/to/openusd-prefix /path/to/pinned-ffmpeg /fresh/install/path
/fresh/install/path/bin/umr-native retarget --root PROJECT --config CONFIG --out RESULT
```

The Warp input contains `bin/warp.so`, `bin/warp-clang.so` and `native/` headers.
The installer copies native ELF dependencies, cuDNN/NVRTC dynamic components,
CoACD, Warp, USD plugin resources and Viser. It rejects Python payloads and missing
linked libraries, detects colliding library basenames, rewrites development RPATHs
to relative paths, and writes source hashes and installed file hashes under `audit`.
`READY` means packaging finished; it is not a full-workflow acceptance certificate.
Supply the original FFmpeg binary, not one whose RPATH was already rewritten by
an older bundle. Otherwise its dependency closure can resolve old, patched system
libraries and correctly trigger the duplicate-basename conflict check.
An optional eighth installer argument supplies the pinned GPU normal-Jacobian
CUBIN. It is copied to `share/umr/cuda/normal_jacobian.cubin` and included in the
hash manifest. Set `batch.normal_jacobian_cubin` to that path under the relocated
bundle when selecting the CUDA backend; the CUBIN must match the target GPU.
Never rewrite the ELF interpreter's own RPATH: an initial packaging experiment
segfaulted before strace startup; preserving the interpreter bytes fixed it.

FFmpeg resolves from `IMAGEIO_FFMPEG_EXE`, then the executable's sibling `ffmpeg`,
then PATH. Viser retains its explicit override and project resource lookup, with
an installed `share/umr/viser-1.1.1` fallback. Warp and CoACD already resolve their
installed native resource paths. User model assets and robot/config/data files
are supplied separately. NVIDIA kernel/graphics drivers stay host-owned.

`native/tests/run_isolated_bundle.sh` relocates the installed tree to `/opt/umr`
and mounts only an explicit TSV allowlist of input/output assets. It exposes the
host's native GPU driver closure and strace tooling, not a Python installation.
Its trace rejects successful Python/venv file access. `check_bundle_viser.sh`
uses this environment for the public folder capture differential suite.
The isolation runner explicitly preserves SOMA model/wrap/device selectors and
`CUDA_VISIBLE_DEVICES`, including an empty selector for CPU-only checks. Referenced
assets still require explicit mounts; development Python directories are not exposed.

Measured deployment checks (correctness, not performance):

- Cold 256-point dataset, three CUDA training epochs, 12 frames: all six dataset,
  checkpoint, slots and output artifacts match the original.
- Complete 3945-frame G1 with raw SMPL-X input preprocessing: all 12 result fields
  match; 7890 directional solver calls complete without Python visible.
- Complete 5771-frame PiPlus soccer: all 12 fields match.
- Complete 3945-frame raw LAFAN BVH conversion: all five fields match.
- Eight folder screenshot/recording/concurrency/failure scenarios match the
  original wire responses and encoded downloads.
- Four-frame G1 EGL render and FFmpeg MP4 export complete without a configured
  FFmpeg environment override. This check makes no new pixel-equality claim.

Evidence is in `docs/native_full_evidence/deployment`. Cold/capture evidence uses
the first bundle; the full G1 check also includes the later NPZ member fix.
Final package alignment is recorded in `docs/native_full_evidence/deployment_final`:
bundle9 uses the binary built from commit `81e90e6935d855e00d71cb5593d5fb69f0101f51`.
All 761 tracked native files were hash-compared with the build workspace; the
only initially stale file was the non-compiled feature contract, synchronized
before packaging. Binary hashes and the bundle file-manifest hash are recorded.
A fresh isolated 256-point dataset, three CUDA training epochs and 12-frame G1
run matched all six existing oracle artifacts, including checkpoint contents.
Fresh outputs were mounted at the oracle's logical paths to preserve metadata;
the oracle payload itself was not exposed to the isolated process. The trace
recorded no Python/venv access. This final check is correctness evidence, not a
new performance measurement or a repeat of every earlier source/viewer test.
Preserve version/ABI pins from `native/dependencies.json`; the bundle is not a
claim of arbitrary-host or arbitrary-driver numerical equivalence.

The optimized final package is bundle10, aligned to commit `d23d949` without
changing compiled sources. The source audit found only documentation/contract
metadata differences, synchronized before packaging. Evidence and exact binary
and bundle-manifest hashes are in `docs/native_full_evidence/deployment_optimized`.
A fresh isolated cold run again matched all six oracle artifacts (256 points,
three CUDA epochs, 12 G1 frames), retaining the same logical metadata paths.
The isolation trace passed the Python/venv-access rejection check. This is a
correctness regression only, not a new performance result.
