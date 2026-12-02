# Native recording migration checkpoint

This is a partial workflow migration. Interactive viewers, multi-result playback,
resource metadata used by browser viewers and pixel reproducibility acceptance
remain unfinished. It is not a new speed benchmark.

The native recording path reads result NPZ directly, selects frames, prepares
source/robot/ground overlays and cameras, normalizes MuJoCo XML, loads XML/OBJ
objects and CSV motion (including HiPHI metadata discovery), renders through EGL
and streams RGB bytes to a native FFmpeg process. No Python interpreter or Python
callback is used by this execution path. The repository retains Python scripts
as the comparison oracle while migration is in progress.

```sh
IMAGEIO_FFMPEG_EXE=/path/to/pinned-native-ffmpeg \
  /path/to/umr-native view --root /path/to/HT_UMR \
  --result /path/to/result.npz --record-video /path/to/result.mp4 \
  --record-width 1920 --record-height 1080
```

Use the same FFmpeg build as the oracle for encoding comparisons. The tested
binary SHA-256 is `0d709a0bed1a43f24cd2c420878c63afea4580671b6949ad19ed124572f3bc3d`.
It may be deployed as an independent ELF executable; a Python package directory
is not required. The current native rendering build uses MuJoCo 3.3.7 and EGL.

The native pipeline also routes the `view` stage to this code. Configure
`view.extra_args.record_video` to record, or `view.dry_run` to validate loading.
Interactive invocation is explicitly rejected until its migration is complete.

Evidence is in `docs/native_full_evidence/view/` and offline differential scripts
under `scripts/benchmarks/native_workflow/check_view_*`. The isolation script
`native/tests/check_isolated_view.sh` runs NPZ-to-MP4 in an ELF-only filesystem and
checks strace for Python access.

Keep the evidence boundaries separate:

- Tested numeric camera/overlay fields, XML structures, object transforms,
  selected qpos and compiled model fields match the original exactly.
- For identical RGB input, tested MP4/AVI/WMV files match byte-for-byte. MKV
  encoded packets match, while container bytes vary even between original runs.
- EGL rendered pixels are not accepted as byte-exact: both implementations also
  exhibit self-run differences in a small number of lowest-bit color channels.
  No precision tolerance or renderer setting was changed to hide this issue.
- Whole-workflow completion and final full-trajectory speed comparisons have
  not been established by this checkpoint.

Native window backends are now available when their optional C++ dependencies
are configured. `--viewer-backend glfw-ui` uses native GLFW controls, ghosts,
PNG snapshots and async video. `--viewer-backend passive` uses the original
MuJoCo Simulate C++ UI. In `--all` mode both choices use passive, matching the
original branch. The Viser and result-directory browser paths remain pending.

Additional CMake paths used in the reference Ubuntu build:

```
-DUMR_GLFW_INCLUDE_DIR=.../deps/gui-native/root/usr/include
-DUMR_MUJOCO_SOURCE_DIR=.../deps/mujoco-native-3.3.7
-DUMR_LODEPNG_SOURCE_DIR=.../deps/lodepng-native
```

The pinned MuJoCo source commit is
`f1d45bd5422c74beddfb0d1deb590a02583d21de` (tag 3.3.7); its lodepng dependency
is `b4ed2cd7ecf61d29076169b49199371456d4f90b`. Both retain their upstream licenses
and are external build dependencies, not Python extensions. PNG development
headers are required for the GLFW capture backend. `native/tests/check_isolated_view_window.sh`
validates the executable in an ELF-only filesystem using a caller-provided
isolated X display; it must not be pointed at an active user display for tests.

The Xvfb first-frame, snapshot and MP4 comparisons are scoped evidence. They do
not close the separate NVIDIA EGL RGB self-variance gate. PNG decoded pixels
match; libpng and the original Pillow encoder produce different file bytes.
