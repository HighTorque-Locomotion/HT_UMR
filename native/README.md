# Native UMR workflow — implementation and acceptance status

`umr-native` is a C++20 executable. It loads raw inputs, models and checkpoints,
constructs and trains correspondence, runs sequential retargeting, exports batches
and serves the existing viewer frontend. Rust Clarabel is called through a C ABI.
Worker subprocesses are the same native executable. There is no embedded Python,
Python callback, Python subprocess or prerequisite Python data conversion in the
native runtime. The original Python code remains an offline reference.

The complete migration is still under acceptance. A successful default path does
not establish equivalence for every configuration, malformed input or legacy
backend. The governing plan is
[`full-native-workflow`](../docs/superpowers/plans/2026-12-01-full-native-workflow.md);
[`feature_contract.json`](feature_contract.json) distinguishes implemented paths,
parsing checks, execution fixtures and remaining coverage.

## Confirmed compatibility defects (2026-12-03)

The current general SMPL/SMPL-X motion loader does not accept the original Pickle/Joblib multi-motion collections. Proximity queries also lack the original scalar fallback after vector-query failure and its candidate-memory guard. These are reproduced/confirmed migration defects, not merely untested options. See the [updated audit](../docs/native_compatibility_audit_20261203.md) for evidence and scoped GPU repeatability results.

## What runs natively

| Workflow | Implemented work | Verified evidence |
|---|---|---|
| SMPL / SMPL-X / SMPL-H | Raw NPZ/PKL model loading, CPU/CUDA LBS, source preprocessing, binding, contacts | [Model family cases](../docs/native_full_evidence/smpl_family/); full G1 3,945 frames |
| LAFAN1 | BVH hierarchy/channels/FK and original SMPL/SMPL-X pose conversion | [Raw conversion and chained G1](../docs/native_lafan_conversion.md) |
| G1 / PiPlus | Original sequential warm starts, forward/reverse selection, all QP assembly, pinned Rust Clarabel, MuJoCo integration and SuperLU LQR | G1 7,890 directional states; PiPlus 5,771-frame soccer; all 12 final fields exact; original dance failure at frame 2,080 preserved |
| Correspondence | Native mesh sampling, original RNG consumption, normalization, training, AdamW, scheduling, checkpoint and slot export | 4,096-point / 500-epoch CUDA fixture plus CPU component cases; [standalone dataset CLI](../docs/native_dataset_cli.md) |
| MimicKit Character | Raw PKL/YAML/MJCF, original exponential-map FK, binding, dataset, training, retarget and orchestration | [Full 78-frame / 4,096-point / 500-epoch cold workflow](../docs/native_character_migration.md), including isolated deployment |
| SOMA / BONES-SEED | Raw BVH/USD, fixed body, MHR CPU identity/shape transfer, procedural transforms, native Warp cold compilation | CPU mid/low/XLO 37-frame exact cases; default GPU MHR equality remains blocked by original self-variation |
| NR | Raw FBX/BVH, original preparation, reduced mesh and retarget | [NR evidence](../docs/native_full_evidence/nr/), complete 5,509-frame fixture |
| AdaPT / objects | Racket composition, object contacts/collisions, asset preparation and correspondence viewer | [AdaPT evidence](../docs/native_full_evidence/adapt/), complete 3,945-frame case |
| HSI / HiPHI / GRAIL | Joblib input, native CoACD/OpenUSD assets, prepare/build/train/retarget orchestration and metadata | [GRAIL](../docs/native_full_evidence/grail/) and [object/HSI](../docs/native_full_evidence/object_hsi/) cases, including full GRAIL and worker failure checks |
| Batch | Discovery, template deduplication, persistent CPU workers, GPU feeders, bounded cache admission, atomic publication, progress, journals, cancellation and cleanup | 1/2/4-worker, mixed-length, failure/recovery and isolated fixtures; [full warm 1/2/4-worker throughput matrix](../docs/native_full_evidence/batch_warm_full_5pairs/) completed for the documented pre-continuation binary |
| Viewer | Native HTTP/WebSocket transport, existing Viser frontend, single/all/folder scenes, playback/camera controls, snapshots/video; MuJoCo EGL/GLFW | [Viewer evidence and boundaries](../docs/native_viser_migration.md), [recording](../docs/native_view_recording.md) |

“Exact” means matching dtype, shape, numerical bytes and semantic metadata/state
on the pinned host. ZIP timestamps and equivalent pickle encodings are not part
of numerical equality. Some malformed-input fixtures currently verify rejection
by both implementations rather than identical error text; individual reports say
which. Missing robot assets are rejection evidence, not successful validation.

The cached and uncached streaming reference paths have different floating-point
operation orders. Native `retarget-batch` preserves each path separately; it does
not silently substitute the cache path for uncached processing.

Latest compatibility changes and versioned evidence: [2026-12-02 continuation](../docs/native_continuation_20261202.md).

Current targeted optimization and full mixed-motion evidence: [source-contact grouping reuse](../docs/native_source_contact_optimization.md).

Matched Python / cpp / cpp_core / full-native timing: [five-round full G1 benchmark](../docs/unified_backend_benchmark.md).

## Native commands

```sh
umr-native convert-lafan --bvh-file INPUT.bvh --model-path MODEL_ROOT --out MOTION.npz --model-type smplx
umr-native build-dataset --root ROOT [original standalone dataset flags]
umr-native build-correspondence --root ROOT --config CONFIG --out DATASET.npz
umr-native train-correspondence --data DATASET.npz --out-dir TRAIN_DIR --device cuda
umr-native prepare-source-cache --root ROOT --config CONFIG --source-feature-cache CACHE
umr-native retarget --root ROOT --config CONFIG --out RESULT.npz
umr-native retarget-accelerated --root ROOT --backend cpp_core -- --config CONFIG --out RESULT.npz
umr-native retarget-batch --root ROOT --config CONFIG --stream-chunk-frames 300
umr-native pipeline --root ROOT --config CONFIG --stage all --skip-view
umr-native batch --root ROOT --config CONFIG --batch-config BATCH_CONFIG
umr-native character-retarget --root ROOT --config CONFIG --slots SLOTS --out RESULT.npz
umr-native character-pipeline --root ROOT --config CONFIG --stage all --skip-view
umr-native nr-pipeline --root ROOT --config CONFIG --stage all --skip-view
umr-native adapt-pipeline --root ROOT --config CONFIG --stage all --skip-view
umr-native hsi-pipeline --root ROOT --config CONFIG --stage all --skip-view
umr-native hiphi-pipeline --root ROOT --config CONFIG --stage all --skip-view
umr-native hiphi-batch --root ROOT --config CONFIG --batch-config BATCH_CONFIG
umr-native capture-regions --root ROOT --config CONFIG --slots SLOTS --out CAPTURE
umr-native prepare-regions --root ROOT --mapping CAPTURE/mapping.npz --mapping-report CAPTURE/mapping.json --slots SLOTS --out PREPARED
umr-native view --root ROOT [original viewer flags]
```

Retarget's PiPlus prepared-region options are `--local-region-prepared` and
`--local-region-audit-dir`; `--trajectory-trace` writes differential diagnostics.
`retarget-batch --prepare-source-cache-only --source-feature-cache CACHE` also
preserves the original preparation-only entrypoint. Set `UMR_BATCH_PROFILE=1`
for stage reports; nested stages overlap and must not be summed as wall time.

## Performance protocol

[Five alternating warmed full-motion pairs](../docs/native_warm_timing.md) compare
the frozen original and native workflow with identical inputs/configs. G1 whole
retarget-call median is 106.224 → 36.895 seconds (2.88×); pure trajectory stage is
79.395 → 17.339 seconds (4.58×). PiPlus whole-call median is 221.331 → 67.984 seconds
(3.26×); trajectory stage is 177.834 → 39.228 seconds (4.53×). Every measured output
matches the uninstrumented original. Rendering is excluded. Initialization plus
one complete warmup is reported separately, not mislabeled as isolated JIT time.
These single-trajectory numbers do not establish batch throughput or completion.

## Build and deployment

CMake >=3.22, C++20, Rust, Boost, libyaml, minizip/zlib, libxml2 and OpenSSL plus
the pinned native numerical dependencies are required. See `CMakeLists.txt`,
[`dependencies.json`](dependencies.json) and [packaging instructions](packaging/README.md).
Compiler flags prohibit fast-math and contraction. Native compilation/execution
does not require a Python interpreter; dependency acquisition and offline oracle
work may use development tooling.

Pin ATen/LibTorch, MuJoCo, BLAS, Clarabel and patched SuperLU to the recorded ABI
and versions. Embree 4.4.0 and libspatialindex 2.1.0 retain original geometry query
behavior. Include cuDNN components loaded dynamically, not only `ldd` dependencies.
OpenUSD 26.11 is built with Python disabled via `deps/build_openusd.sh`; a normal
Python-enabled usd-core wheel is not a substitute. CoACD uses its native C ABI.

The relocatable bundle includes native libraries, Warp compiler/headers/generated
sources, native USD plugins, FFmpeg and the existing Viser frontend. Models and
robot assets are supplied separately. Robot asset workspaces must permit original
modified-MJCF cache writes, or use a private writable copy. The host supplies its
NVIDIA driver. Isolated filesystem checks cover cold build/train/retarget, G1,
PiPlus, Character, LAFAN conversion, batch and rendering fixtures; they do not
constitute complete deployment coverage for every source/configuration.

SOMA assets retain original discovery and `UMR_SOMA_ASSETS_PATH` behavior.
`UMR_WARP_ROOT`, `UMR_WARP_SOURCES`, `UMR_WARP_CACHE` can override native resources;
default resources resolve relative to the executable and cache under
`$HOME/.cache/umr/warp`. Vendor TorchScript `.pt` files load directly in C++.

## Open release gates

- Default GPU SOMA/MHR original atomic/sparse reductions self-vary; deterministic
  or shared-fit diagnostics are not accepted replacements for that baseline.
- Dynamic configuration, legacy scalar/schema and malformed-input envelope;
  historical `cpp`/`cpp_core` selector compatibility must not silently substitute
  different numerical semantics.
- Remaining source-specific isolated deployment and viewer/lifecycle branches.
- Complete cold/warm batch end-to-end performance matrix, mixed full motions,
  final current-binary regression, independent whole-branch review and release.

All original runtime Python files remain in the repository as reference. Their
presence is distinct from runtime dependence; the native dependency closure is
checked by linked-library inspection and exec/file traces in isolated filesystems.
