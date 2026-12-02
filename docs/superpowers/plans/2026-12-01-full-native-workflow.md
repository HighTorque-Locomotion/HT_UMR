# Full Native UMR Workflow Implementation Plan

> Implement with superpowers:executing-plans. Independent plan review is required BEFORE implementation. This supersedes the scope and completion definition of the earlier native-exact plan; its experiments remain evidence, not final delivery.

**Goal:** Run the complete existing UMR workflow in C++/Rust, without a Python runtime, preserving functionality, numerical process and results.

**Architecture:** A C++20 executable owns config, data/model loading, correspondence construction/training, source preprocessing, sequential retargeting, postprocessing, batch execution and export. Rust owns the pinned Clarabel solver through a versioned C ABI. Existing cpp/cpp_core and exact CSC implementations are inputs to the port, accepted individually after equivalence checks; Python remains only the frozen offline oracle and development test tooling.

**Tech Stack:** CMake/CTest, C++20, Rust/Clarabel 0.11.1, MuJoCo 3.3.7, matching native ATen/LibTorch, BLAS and SuperLU, native JSON/YAML/ZIP/NPY readers, native graphics and ffmpeg where used by existing rendering.

**Spec:** User requirement: all remaining runtime Python must migrate; functional, process and result equivalence. Baseline 66441b7 plus documented old acceleration comparisons; do not silently redefine the reference as accelerated results.

## Global constraints and final acceptance

- No Python executable, embedded CPython, Python subprocess, Python callback, AST injection, libpython linkage, or fallback in the delivered runtime. No prerequisite Python conversion of user data, model assets or checkpoints.
- Existing raw inputs, configurations, stages, robots and feature branches remain in scope. Unsupported branches are unfinished work, never a successful substitute.
- Match dtype, shape, array bytes, field semantics, ordering, frame selection, warm starts, iterations, constraints/cones, QP matrices, settings, solver status, intermediate boundary states and final outputs on the pinned host. No tolerance relaxation. Preserve known failures and their first failing frame/state.
- Floating-point compilation: -ffp-contract=off -fno-fast-math. Use baseline numerical operation order and native dependency versions. Do not assume Eigen/BLAS/LibTorch replacements are equivalent.
- Scheduler interleaving and file container timestamps may differ; per-trajectory computational order, task identity, atomic publication, errors and output semantics may not. Numerical arrays remain exact. Threading changes require the same gate.
- Clean native deployment must run with Python and the venv unavailable; bundle native shared libraries outside the venv. Audit exec, file accesses and dynamic library dependencies, including cold-start build/train and visualization.
- Final benchmark: complete 3945-frame G1 trajectory and a separately baseline-successful complete PiPlus trajectory, with matched inputs/configs, warmed runs, initialization/JIT separated, no rendering in timing. Include one/many trajectories with 1/2/4 workers, mixed lengths, cold and warm cache. Report distributions and total end-to-end time, not only the fastest kernel.
- No claimed speedup until the matching correctness case passes. A staged implementation is NOT completion of this plan.

## Review focus

1. Cold start without slots/cache must build and train natively (Task 5).
2. PiPlus local-region/contact/HOI and known failure behavior cannot be dropped (Tasks 6–7).
3. Legacy files, YAML inheritance, dtype/order and malformed input behavior need compatibility (Tasks 1–3).
4. RNG, tied sort keys, reduction order and sparse solve ordering can cause hidden drift (Tasks 4–8).
5. Worker failure, cancellation, full storage and colliding output paths must preserve task/output integrity (Tasks 2, 9).

## Interfaces and ownership

Create `native/CMakeLists.txt`, `native/include/umr/{config,array,motion,model,correspondence,retarget,batch,export}.hpp`, implementation under `native/src/`, tests under `native/tests/`, offline oracle tools under `scripts/benchmarks/native_workflow/`.

- `Config load_config(path, root, use_default_extends)` retains insertion-ordered JSON values, provenance and path resolution. `RunOptions parse_cli(argv)` retains all entrypoint options.
- `Array` carries dtype descriptor, shape, C/Fortran strides and owned/mapped bytes, without implicit conversion. `MotionCollection read_motion(path, Config)` retains original alias insertion order and metadata.
- `Model load_model(Config)`; `SourceFeatures preprocess(Model&, Motion&, Config)`; `Correspondence build_and_train(Model&, Config)`.
- `RetargetResult retarget(SourceFeatures&, Correspondence&, Robot&, Config, TraceSink&)`; the trajectory loop owns previous frames and anchors. `TraceSink` records ordered typed boundary values without changing arithmetic.
- `BatchReport run_batch(Config, TaskExecutor&)`; worker executable is the same native binary. `void export_result(path, RetargetResult&, Config)` uses atomic publication.
- Each interface must gain concrete fields from the corresponding frozen Python inputs before its implementation, with schema fixtures; interfaces above define ownership, not permission to omit fields.

## Task 0 — Dependency feasibility and reference repeatability

This gate precedes numerical implementation; config/file work can proceed independently. Create `native/probes/`, `native/dependencies.json`, and a native-only install directory. Record dependency source/version, binary hash, compiler/options, ABI, BLAS integer width, CUDA architectures and transitive shared libraries.

- [ ] Compile/run standalone MuJoCo FK, ATen CPU/CUDA operators, BLAS reduction, actual SciPy sparse backend and Clarabel QP probes. Verify Clarabel wheel feature/backend equivalence, not version alone. Locate the Rust toolchain or install a pinned toolchain outside production environments. Trace runtime with venv/Python inaccessible; copying native libraries is allowed, loading Python extension modules is not.
- [ ] Verify SOMA/Warp kernel generation and loading can be performed natively from shipped native source/assets; precompiled kernels alone cannot hide a required Python cold build. Record CUDA toolchain/runtime compatibility.
- [ ] Repeat the unchanged original training/preprocessing/retarget configuration before expecting cross-language byte equality. Trace RNG states and the first self-divergence. Do not silently enable deterministic algorithms, alter batch size or change threads to make the reference repeatable. Such changes require a separate explicit baseline decision; until resolved the corresponding module remains blocked, not approximately accepted.
- [ ] Differential probes compare complete solver diagnostics and matrix bytes, including single/multiple RHS sparse solves and anchored/unanchored paths. A different sparse backend may not be substituted merely because it is mathematically equivalent.

## Task 1 — Freeze the whole feature contract and migrate config

Sources: `humanoid_retarget_config.py`, every `humanoid_retarget_pipeline*.py`, batch config discovery and retarget argument parsers. The initial `native/feature_contract.json` now enumerates 22 source entrypoints and 494 argument declarations, plus 10 explicitly named workflow groups. These are inventory counts, not implemented-feature counts. Dynamic config/branch fixture expansion is still required. Create config module, CLI and config oracle tests.

- [ ] Enumerate every runtime entrypoint, stage, config key, input format, robot-specific hook and output field into a machine-readable coverage table with source symbol, native owner, fixture, status. Mark all initially unimplemented.
- [ ] Add differential config fixtures: JSON/YAML, implicit defaults, multiple extends, legacy configs redirects, null sections, root-relative vs dot-relative paths, aliases, ordered CLI conversion and invalid values. Assert equal normalized values/order or equivalent failure category; cycles must not become successful configs.
- [ ] Implement config normalization and `umr-native inspect-config --root ROOT CONFIG`; no retarget success stub. JSON/YAML libraries must preserve baseline scalar types and map insertion order.
- [ ] Run native CTest and Python oracle comparison; retain fixture hashes and exact results.

## Task 2 — Native file and cache layer

Sources: `source_feature_storage.py`, `batch_observability.py`, motion/model serializers. Create `array.cpp`, `archive.cpp`, `cache.cpp` and tests.

- [ ] Freeze golden NPY/NPZ fixtures (C/F, endian, empty, strings, noncontiguous views serialized, compressed/uncompressed) and supported pickle/joblib model/motion schemas. Match legitimate schema semantics without executing Python code; inventory actual opcodes first.
- [ ] Implement typed NPY/NPZ, mmap/chunk stores, metadata and native legacy schema decoder. No conversion subprocess. Preserve arrays and key insertion order; internal archive timestamps need not match.
- [ ] Test short/reverse slices, truncated files, output collisions, failed writes, atomic replacement, cleanup and handle lifetimes. Never publish a partial successful output.

## Task 3 — All source readers and robot assets

Sources: `smpl_surface_retarget_common.py`, `soma_source.py`, `nr_source.py`, original LAFAN adapter, model loaders, local-region/configuration and object-source modules.

- [ ] Locate and freeze raw LAFAN conversion as part of the end-to-end input contract, alongside SMPL/SMPLX NPZ/PKL/joblib, flat NPY, SOMA/BONES-SEED BVH/USD, NR and HOI/HSI assets.
- [ ] Implement each parser natively with exact hierarchy/channel order, transforms/units, sequence aliases, frame slicing, shape and joint mapping. Keep G1 and PiPlus XML/assets and robot-specific handling unchanged.
- [ ] Compare parsed arrays/metadata before any FK, including invalid channels, missing models and mixed directories; require a fixture for each format before marking it implemented.

## Task 4 — Models and numerical compatibility

Create native SMPL/SMPLX/SOMA and numerical compatibility modules. Reuse baseline native libraries outside Python packaging.

- [ ] Inventory ATen operator graph, shape batching/OOM retries, RNG streams, sorting ties, BLAS dispatch and sparse solver version/order. Record versions and fingerprints.
- [ ] Port model loading/LBS/FK and SOMA Warp functionality to native operators/CUDA with identical arithmetic and dtype. Reuse generated kernels only if callable without Python and validated; otherwise translate and compare intermediate operators.
- [ ] Port NumPy-specific sort/reduction/matmul behavior where required; do not replace it by mathematically equivalent reordered sums. Match memory layouts/BLAS dispatch.
- [ ] Validate CPU/GPU model outputs and preprocessing for every source path, including ground normalization, skinning, binding and collision preparation. First mismatch blocks downstream acceptance.

## Task 5 — Cold correspondence construction and training

Sources: build correspondence entrypoints, `train_correspondence_template_residual_ae.py`, local-region preparation. Create native builder/trainer.

- [ ] Implement `native/src/numerics/rng_compat.cpp`: separately preserve CPython random, NumPy legacy RNG and Torch CPU/CUDA generator algorithms/state serialization, distribution transforms, consumption counts, DataLoader shuffle and worker seeding. Standard C++ distributions with the same seed are not substitutes. Compare full batches before parameter updates.
- [ ] Capture seeded dataset generation, sample order, normalization, nearest-neighbor/geodesic ties, initial parameters, losses, gradients, optimizer/scheduler states and saved checkpoint schema.
- [ ] Implement native mesh sampling/KD-tree/geodesics and LibTorch training retaining exact operators, seeds/RNG streams, parameter order, AdamW optimizer and checkpoint behavior. Verify actual Python `torch.save` checkpoints; matching C++ function names do not establish format compatibility. Python checkpoint files must be read/written natively where existing workflows use them.
- [ ] Validate fresh training, resume and cached slots selection for G1/PiPlus. If GPU baseline itself is nondeterministic, diagnose/freeze the reference protocol; do not substitute statistical similarity as acceptance.

## Task 6 — Complete residual, constraints and solver bridge

Reuse `umr_acceleration/batch.cpp`, conic implementation, Clarabel Rust crate and `native_exact/constraints.cpp`; replace Python adapter/AST dispatch entirely.

- [ ] Test old kernels separately against original arrays to locate drift before integration; retain equivalent components and fix the first differing operation in others.
- [ ] Implement all kinematics, residual/Jacobian, contact selection, bounds, hard/soft constraints, slack/SOC branches and QP assembly in C++. Preserve sparse ordering and finite-bound semantics.
- [ ] Extend versioned Rust ABI to all required settings/cones/dimensions and complete status/x/s/z/objective/residual diagnostics; preserve upstream errors, not only a generic negative status. No old dimension>35 Python fallback.
- [ ] Verify individual QPs and ordered trajectory traces. Keep original construct/solve policy; solver reuse or a new solver is a separate optimization after equivalence, not bundled here.

## Task 7 — Complete trajectory state machine

Sources: surface/body-segment retargeters, forward/reverse processing, HOI/HSI and PiPlus local regions. Create `trajectory.cpp` and feature-specific modules.

- [ ] Freeze frame-level warm starts, previous-two-frame states, anchor/contact transitions, iterations, early stopping, retries and failure paths.
- [ ] Move the complete loop to native C++; no per-frame host callback. Preserve sequential warm start and direction merge; no trajectory-level reformulation.
- [ ] Validate full G1 and PiPlus trajectories with exact ordered boundary traces. Preserve the existing PiPlus failing frame/status; additionally include a baseline-successful PiPlus input to prove successful output behavior.

## Task 8 — Postprocessing, output and visualization

Sources: DP/merge/LQR, output serializers and viewer/render entrypoints.

- [ ] Freeze all postprocessing inputs/outputs and sparse solver dispatch. Use the same SuperLU implementation/options/order where baseline uses it, not an arbitrary Eigen substitute.
- [ ] Implement output fields, metadata, sorting, frame IDs, velocities and configured smoothing exactly. Compare every serialized array and semantic metadata field.
- [ ] Implement native visualization/render transport and MuJoCo rendering; retain existing frontend if appropriate with a native server. Compare robot poses, camera/time/asset behavior; rendered images need a separate deterministic rendering check and are excluded from speed measurements, not from functionality.

## Task 9 — Entire batch execution and storage lifecycle

Sources: batch entrypoints, dispatcher, persistent workers, admission, cache and observability modules.

- [ ] Freeze task discovery/order/IDs, reservation accounting, preprocessing overlap, cache reuse/invalidation, worker initialization, failure quarantine, logs, progress, resume and cleanup.
- [ ] Implement native persistent CPU workers and GPU preprocessing owners, bounded memory/storage admission, mmap data transfer and atomic output publication. Preserve task computations; avoid oversubscribing BLAS/OpenMP.
- [ ] Test single/many trajectories with worker counts 1/2/4, mixed lengths, empty batch, preprocessing failure, worker crash, cancellation, write failure, duplicate outputs and restart. Check results and task accounting, not nondeterministic wall-clock log order.

## Task 10 — Clean deployment and final release gate

- [ ] Build a native-only install tree; audit linked libraries and process/file traces with Python, scripts and venv inaccessible. Exercise raw-input cold build/train, warm single/batch retarget and render, not just `--version`.
- [ ] Require zero unimplemented entries in the reviewed feature contract. Offline Python tests may remain in repository but not in runtime dependency closure.
- [ ] Run exact component/full-trajectory/error equivalence matrix on the 4060. Known PiPlus frame-2080 failure is a failure-equivalence test only, not a 3945-frame successful performance result. Report input frames, completed frames, directional frame calls and QP counts for every case. Use at least five alternating paired trials for performance. Report pure retargeting separately from end-to-end cold/warm workflow. Separate traced verification from clean timing; run repeated matched warmed trials and cold initialization, report stage times, total wall time, per-frame times, RSS/PSS and bytes read/written.
- [ ] Fresh independent final review; fix findings; publish native binary/build instructions, coverage/equivalence artifacts and benchmark report on the new branch. State unsupported or unresolved items as incomplete, never as an accepted scope reduction.

## Plan review and execution record

Independent reviews completed 2026-12-01 before implementation:

- Scope reviewer required a concrete entrypoint/stage inventory, early dependency gate and explicit RNG compatibility. Addressed by feature_contract.json, Task 0 and Task 5. AdaPT prepare/viewer, character, HiPHI default injection and batch branches are explicit inventory groups.
- Numerical reviewer required unchanged-baseline repeatability, dependency/ABI probes and separation of successful PiPlus performance from its known failed trajectory. Addressed by Tasks 0, 5 and 10; no deterministic-mode baseline changes are authorized silently.
- Self-review: all five review-focus risks map to tasks; runtime Python escape routes are prohibited. Initial inventory is not a complete fixture matrix, and numerical dependency feasibility is not yet established. These are explicit execution gates, not scope reductions.

Disposition: plan accepted for execution with the above gates. Begin Task 0 probes and Task 1 contract/config work. Numerical implementation may proceed only after its dependency and repeatability gates pass. Final completion remains Task 10, never any intermediate milestone. Track status as verified workflow paths / inventoried workflow paths, with Python dependency closure separately reported.

### Execution ledger — 2026-12-01

- Started Task 0 and Task 1 after incorporating both independent plan reviews. No workflow group is complete.
- Ruling: upgrade native C++ standard to C++20 because the pinned ATen headers reject C++17. This changes the build requirement, not the reference algorithm; compiler flags still prohibit contraction/fast-math.
- MuJoCo and ATen CPU/CUDA native probes pass on 4060. The initial CUDA probe failed because `--as-needed` dropped the registration library; retaining that library fixed the probe. Hidden-venv deployment also passes. This does not prove whole-model equivalence or a Python-free complete runtime.
- Initial JSON config loader has 12 oracle cases. Success cases match values/types/insertion order; error cases currently prove only normal nonzero exit. YAML, arbitrary-precision integers and structured failure-category compatibility remain release blockers. JSON depth-40 and upper-case YAML routing were added following review. Lossy integer saturation is rejected pending an exact representation.
- Code review additionally corrected the deployment log scanner's POSIX regex. Final deployment must make all Python runtimes inaccessible, not merely hide the original venv.
- Numerical implementation remains gated on remaining BLAS/sparse/Clarabel/SOMA feasibility and unchanged-baseline repeatability. Final benchmark and full-workflow release are not started or claimed complete.

### Execution ledger — continued after user “开始干”

- Replaced the lossy fixed-width json-c representation with native ordered values
  carrying arbitrary integer digits. Added libyaml conversion and structured
  error categories. RED: new YAML/big-integer/error fixtures failed; GREEN:
  20 synthetic cases and 21 actual repository JSON configs match. Less common
  YAML types/aliases and complete helper/CLI semantics remain pending.
- Implemented scalar NPY/NPZ/mmap storage and new-array generation, including
  atomic publication and native ChunkStore. RED: native cache command and chunk
  interface absent; subsequent regressions caught Unicode ZIP flags, datetime
  dtype syntax, malformed header acceptance and version comparison differences.
  GREEN: mixed dtype/layout round trips, new arrays, chunk output/failure cleanup,
  Unicode digit filenames, invalid headers and collision tests pass.
- Full 3945-frame existing cache: 21 arrays, 677,849,020 bytes equal after native
  export. A second run in an ELF-only root filesystem also matches. This is not
  whole-trajectory numerical equivalence. ASan/UBSan fixture suite passes.
- Found the existing scoped Rust toolchain under the prior engineering research
  directory. The wheel advertises faer_sparse; its binary references faer 0.21.9.
  Native standalone replay now enables faer-sparse and locks dependencies, with
  serde_json float_roundtrip to avoid transport rounding. All 3964 diagnostic /
  captured QPs match x/s/z/objective/residual bits and status/iterations. Production
  C ABI, solver state integration and full trajectory tests remain pending.
- No tolerances/objectives/constraints changed. No performance claim is made.
  The original Python pipeline was not switched to these experimental modules.
- Fresh storage/Rust checkpoint review found no blocking defect in the inspected
  implemented paths. Added F-order multidimensional chunks, zero-width arrays,
  shape/dtype changes and ZIP CRC corruption coverage; tests pass. Public Array
  metadata remains an internal trusted API, not a validated foreign-buffer ABI.
- Final checkpoint keeps all complete-workflow stages open. This commit is a
  reproducible starting point for subsequent implementation, not a release or
  permission request to continue.

### Continuing execution ledger — native numerical core

Ruling: implement and verify the complete cached-source numerical chain before
raw-source/model/training integration. This is dependency-led execution, not a
scope reduction; no complete workflow group is marked finished.

Implemented C ABI Rust Clarabel ownership, reference BLAS dispatch, indirect
sorting, grouped slot kinematics/caches, bounds/clamp, residual/constraint frame
iteration, sequential/bidirectional trajectory ownership, DP selection, cached
source normal transport/heading, pinned native SuperLU and LQR assembly/anchors.
Original Python production entrypoints are unchanged.

Evidence: complete 3945-frame G1, 7890 directional frame calls, original reference
rerun. Forward/backward **float64** states and costs are bit-exact; float32
trajectories/costs, DP scores/mask/selected trajectory and post-LQR final float32
qpos are bit-exact. This uses existing source cache and captured robot binding;
it does not accept raw-source preprocessing or full native deployment.
Additional tests: 64 frame configurations x 3 iterations; 10 bidirectional
12-frame trajectories; 2000 heading cases; 256 transported normals; 15 sparse
solves; 25 LQR cases. Geometry migration: native SciPy cKDTree plus CPython
integer-set insertion order, 24 cases; mesh binding, 12 cases; five primitive
meshes plus transformations/binding, 3 cases. Actual G1 4096-slot binding geom
IDs/local positions/local normals all bit-exact. Native config-driven binding
and slot-file reader are next integration work.

Ruling: an additional requesting-code-review pass was performed at this large
numerical-core boundary before upstream integration; final whole-branch fresh
review remains mandatory. Reviewer found missing CSC validation in SuperLU
adapter. Reproduced the malformed-input segfault in an isolated test process,
added dimension/CSC endpoint/monotonicity/index/narrowing checks, and verified
five malformed cases now reject cleanly while 15 valid sparse cases remain exact.
Review was static and non-exhaustive, not final acceptance.

Still pending: raw input families, full asset/legacy serialization, native
source model/feature generation, correspondence construction/training,
production CLI/batch/export integration, renderer, PiPlus full acceptance,
full edge/error coverage, deployment without Python and final performance matrix.

### Source-model migration checkpoint (continuing, not acceptance)

Implemented direct native SMPL-X NPZ loading and ATen CPU/CUDA blend shapes,
Rodrigues, joint transforms, skinning, landmarks and translation. The native
runtime reads motion NPZ/flat NPY directories, frame slices, human scaling,
model-directory/overlay assets, cached models, chunking, batch probing and
OOM retry. Probing uses the original search procedure; **OOM-triggered batch
selection and allocator-lifetime equivalence are not yet accepted**. Python
remains only the offline reference in these tests, never called by this runtime.

12 base-model and 12 overlay cases, 10 motion-reader/scaling cases, and 18
runtime cases pass bitwise on the 4060. Full 3945-frame original motion, fixed
300-frame CUDA batches: all 10475 vertices and 127 joints are byte-identical;
see `docs/native_full_evidence/body_full_motion_parity.json`. This is the body
forward stage, not a full end-to-end retarget acceptance.

Native source surface samples/normals/face rotations, source-coordinate
transforms and template centering pass 12 cases, including degenerate faces.
Native ground maps, nonadjacent pair selection, threshold and per-body-pair
clearance maps, rank weights and ordered merge pass 15 cases (up to 456 slots,
including ties). Native actual G1 robot reference normals also match exactly.

Still pending: PKL/object-array readers; all raw/source families; model and
metadata edge cases; source-feature integration and full contact-cache replay;
correspondence construction/training; full PiPlus, export/render/batch/CLI;
isolated runtime and final performance/acceptance matrix. Completed workflow
groups remain **0/10**. No speedup is claimed from these correctness checks.

Follow-up: native PKL data decoder supports tested NumPy numeric array formats
across protocols 0–5, including the repository's original segmentation PKL.
13 format cases passed; PKL SMPL-X forward passes another 12 CPU/CUDA cases.
Sparse/chumpy/custom-object model variants remain unaccepted. Native
SeedSequence/PCG64 and without-replacement sampling pass 63 sequence-sensitive
cases. Native segment labels, upper-arm split and slot sampling now replace the
label/selection fixtures in the full source-feature run: all 16 numerical
fields over 3945 frames match the existing cache byte-for-byte. The runner still
uses a resolved-arguments fixture; CLI preparation is the next integration step.

Native argparse/default resolution passes 14 valid config/override cases;
the original oracle rejects two AdaPT configs (4 combinations), so those are
not included as passing cases. XML floating-root/inertial/path rewriting passes
15 cases with exact emitted bytes. All 5 CTest checks passed before the CLI/XML
additions; component checks for those additions passed separately. Error-edge,
HOI/HSI module differences and full raw/source-family scope remain pending.

### CLI integration and interpreter-free G1 evidence (continuing)

Added native `prepare-source-cache` and cached-source `retarget` commands. They
accept original config/CLI arguments, read the original SMPL-X motion/model and
slots, derive template betas/name/scale, bind and label source slots, generate
features on CUDA, build robot XML and geometry, configure limits/collision
caches, solve both directions, merge, LQR-filter, and write the original 12 NPZ
fields including object-dtype joint names. No Python preprocessing fixture is
required by these commands. Existing correspondence slots remain an input;
this does NOT cover correspondence cold construction/training.

`native/tests/check_isolated_retarget.sh ... true` ran both native commands in
an ELF/asset-only bubblewrap filesystem on the 4060. CUDA device nodes and
native driver libraries were explicitly mounted. No interpreter, repository
scripts, Python module or Python extension was mounted. Successful access to
Python executables/libpython/.py/.pyc was absent from both strace logs. Complete
3945-frame G1 output matches the original result in **all 12 fields**, including
bitwise qpos and exact object-array names. Source CLI cache matches all 21
fields. See `isolated_g1_end_to_end_parity.json` and
`native_cli_features_parity.json` in the evidence directory.

The earlier host CLI comparison used a different output basename and therefore
had a different derived XML path; the isolated comparison uses the same basename
and passes all metadata as well. Native result writes now preserve the original
umask-derived new-file permissions and existing-file mode (the later link-semantics review below corrects the initial atomic result writer).

Not accepted yet: uncached reverse streaming, shared-beta correspondence
transfer, raw BVH/SOMA/NR/HOI/etc., compressed joblib collections, sparse/custom
PKL objects, metadata edge cases, correspondence training/resume, full PiPlus,
batch/export/render matrices, OOM selection equivalence and performance. Keep
workflow-group acceptance at 0/10 until each complete group satisfies its plan.

### PiPlus/non-batch migration and training core (continuing)

The native CLI now also implements the original non-batch SMPL-X feature order:
full-body evaluation, ground subtraction before scaling, and float64 face
rotations before casting transported normal targets to float32. This is kept
separate from the batch cache path, whose different order/rotation precision is
part of its existing contract. It does not change either reference algorithm.

`--local-region-prepared` loads the existing prepared region artifacts, restores
at most ten calibrated boundary labels before sampling/cost construction, and
applies body/geom-ordinal local bindings. The original audit pose's omission of
mimic updates is preserved separately from normal binding. `--local-region-audit-dir`
writes source calibration, mapping NPZ (including object None joint names), and
per-part mapping JSON. The source XML path in mapping metadata is deliberately
the original configured XML, while result metadata names the generated floating
XML, matching the two original consumers.

Verified on RTX 4060:

- All 4096 PiPlus binding slots, including root points, and projection error are
  bitwise equal to the original local-region adapter.
- Full 3945-frame PiPlus source pass: sixteen captured fields are bitwise equal,
  including all 4096 transported normal targets and source contact data.
- The original dance failure is preserved at frame 2080 with
  `PrimalInfeasible`. All preceding 2080 float64 poses/costs are bitwise equal;
  final failure status and all mapping/audit fields agree after correcting the
  XML metadata field. This remains an expected failure, not a successful clip.
- A separate complete 5771-frame OmniContact soccer sequence succeeds with the
  same PiPlus solver/constraints and an explicit fixed SMPL-X template matching
  the existing correspondence. All 5771 float64 poses/costs, mapping/audit data,
  and all twelve final result fields match exactly. See
  `piplus_soccer_protocol.json` for the input/template distinction. An independent
  repeat of the original run regenerated its final export after a shared output
  path collision; the ambiguous interim copy is excluded from acceptance.
- G1 regression after these changes: isolated ELF-only GPU source generation
  and complete 3945-frame bidirectional retarget still pass. All 21 cache fields
  and all 12 result fields match; no Python runtime access in syscall traces.
- Directory NPZ collection aliases, ordering, sequence indexing and rejected
  selectors: 23 differential cases. BVH/legacy collections remain pending.
- Native PointNet residual AE initialization, forward/loss/backward, BatchNorm
  state and three AdamW steps match Python on CPU and CUDA for 8 initial cases.
  CUDA uses ATen foreach operations in the same order as Python AdamW rather
  than the C++ frontend optimizer's different implementation. Production-shape
  checks are in progress; this is not yet a cold-training workflow acceptance.

Further work is still required: dataset sampling and augmentation RNG,
DataLoader ordering, scheduling/checkpoint/export integration, source formats,
shared-beta transfer, complete batch/renderer/orchestration, and final paired
performance matrix. Broad workflow acceptance remains 0/10; no timing claim
is made from overlapping correctness jobs.


Checkpoint review correction: direct result writes must follow the original
`np.savez` open/truncate behavior, including symlinks and hard links. The earlier
plan's blanket atomic-publication wording is too broad: staging/rename belongs
to the existing cache/batch publication layers, not to every direct CLI result
save. A failing symlink test reproduced the review finding; direct native NPZ
writes now preserve links, inode and permissions (five tests pass). The cache
writer keeps staging/rename. Non-batch ground-alignment configuration aliases
and invalid values are now matched separately from cache-construction behavior
(seven actual source-path differential cases pass). Independent static review
confirmed both corrections; full-workflow acceptance is still outstanding.

The training numerical suite now includes the production 4096-point,
1024-latent/512-hidden network on CPU and CUDA: ten cases, three AdamW updates
each, exact parameters, gradients, buffers, losses and optimizer states. Legacy
NumPy MT19937/Gaussian/permutation/choice and CPython integer-seeded uniform RNG
match twenty interleaved-stream cases. Dataset augmentation and full training
integration continue.

Native training augmentation now passes 27 sequence-sensitive cases (rotation,
noise, dropout, permutation and post-call RNG state, including empty-keep
failure), up to 4096 points. The final storage correction passed a fresh
interpreter-free full G1 cached solve; all twelve output fields remain exact.
Six native CTest checks pass, including local-region label boundary rejection.

### Training and cold dataset checkpoint (2026-12-01, not whole-workflow acceptance)

- Native `train-correspondence` now owns dataset reading, normalization/sorting, Euclidean/geodesic graphs, legacy NumPy/Python augmentation RNG, Torch epoch ordering, model/loss/backprop, AdamW, cosine scheduling, periodic/final checkpoint and all 24 slots fields. Native checkpoint ZIP/pickle is readable by original `torch.load`; no Python executes in the runtime.
- Full CLI oracle: CPU/CUDA x three batch/scheduler/normalization combinations, three epochs each, exact latest/final checkpoints and slots. Another six cases include per-epoch dynamic resampling and geodesic graphs. Another six use the real SMPL-X/G1 meshes, including Embree first-hit filtering.
- Production-sized oracle: real 4096-point G1 correspondence dataset, latent 1024/hidden 512, CUDA, batch 2, 500 epochs, cosine schedule; epoch 250 and epoch 500 checkpoint/model/optimizer/scheduler plus all slots fields exact. This is a correctness fixture, not a speed result or a claim that these override flags are original production defaults.
- Model/AdamW standalone 10 cases, geometry 77 cases, epoch order/schedule 18 cases, surface sampling 20 cases including real meshes. Training args four fixtures plus existing retarget argument regression passed.
- Isolated GPU trainer ran with only native ELF libraries, the data file and output directory mounted. cuDNN components loaded by `dlopen` are explicitly included (ldd alone missed them). No interpreter/modules/extensions were available. All 24 final slots fields matched the original. This does not yet establish isolated cold builder/full pipeline or all source formats.
- Native cold dataset builder command is added for SMPL-X human templates and configured robot mesh sampling. G1 passed all 31 fields at 256 and full 4096 points; PiPlus passed all 31 at 256 points. Other model/source branches, reuse/invalidation and orchestration are still unfinished.
- Review caught unchecked Embree allocation handles and constructor leaks; corrected with RAII and allocation checks, reviewed again. Fault injection remains unrun.
- A transient real-G1 first-hit mask discrepancy (53 sampled candidates) occurred during initial integration. After rebuilding with verified official release headers, inputs and 465244 ray hits matched, six independent mask runs matched, full sampling and dynamic training matched. The causal explanation of that earlier mismatch is NOT proven; retain this fact and do not call it a numerically proven header fix.
- Embree headers are from the exact official 4.4.0 Linux release used by embreex 4.4.0.post1, archive SHA256 verified. Link only native libembree4, never the Python extension.
- Original trainer has no resume/load-checkpoint CLI; preserve its actual fresh-training/checkpoint-export contract. Batch resume/reuse remains required. Do not add an invented training-resume requirement.
- Overall acceptance remains incomplete: full batch lifecycle, visualization, all reader/model branches, PiPlus preparation and final timing matrix are still pending. No final migration-complete or speed claim.

Further cold-stage checks: full 4096-point PiPlus dataset also matches all 31
fields. G1 cold builder passed in the ELF-only filesystem with all 31 fields
exact. A separate 500-epoch training run on the freshly built G1 dataset passed
all checkpoint/slots comparisons (the earlier historical dataset is not assumed
to be identical). Linking training/Embree into the executable retained all 12
full-trajectory G1 result fields in a fresh isolated cached-source regression.
Dataset review found explicit human-slot aliases, optional missing gender models,
and scalar/nested beta coercion differences. All three were corrected and four
end-to-end builder regression fixtures passed. Other-source implementations and
full orchestration remain unfinished.


### Pipeline and batch checkpoint (2026-12-02; whole-workflow acceptance still incomplete)

- Added native pipeline stage orchestration, explicit-defaults merge/path ownership,
  compatibility checks, force/reuse handling and native batch CLI/worker IPC.
  Six description/argv fixtures, eight defaults fixtures, three primitive
  object-name reuse fixtures and two inventory/correspondence-only fixtures pass.
- Cold pipeline fixture: 256 points, three CUDA epochs, 12 frames. Dataset,
  latest/final Torch checkpoint, slots and all result fields exact; warm reuse
  preserves file bytes and mtimes. Repeated in an ELF/assets-only filesystem,
  without mounting prepared datasets/slots, with matching checkpoint contents.
- Integration caught a real semantic distinction: uncached original streaming
  and cached original preprocessing differ in intermediate normal precision and
  ground operation order. The first attempted native integration matched the
  cached original, but differed from uncached qpos by up to 5.9604645e-08 on a
  12-frame fixture. Restored uncached normal transport, ground-before-scale and
  direction-specific chunk/model execution. Full 3945-frame uncached test now
  matches 7890 float64 states/costs and all 12 final fields. Reference outputs
  were preserved before rerunning at identical paths; output-derived robot XML
  names are not ignored as numerical noise.
- Native memory and NPY-cache preparation retain all 21 fields. Native batch
  performs shell-free process spawning, persistent CPU/GPU worker requests,
  admission across preprocessing/queue/consumption, journals and summaries.
  Mixed-length direct 2-worker, NPZ 1-worker and NPY persistent 2/4-worker
  fixtures match results and semantic summary fields. Timing values, UUIDs and
  physical archive sizes are measured separately, not forced equal.
- Failed-source recovery fixture runs good/bad/good inputs: original and native
  retain both successful results, report the reshape failure, and remove all
  source caches. Reuse reruns only the failed input. Four workers also pass in
  an ELF/assets-only filesystem with no interpreter/modules available.
- Profiling names/call counts/statuses match original for NPZ preparation, NPY
  preparation, cached solve, uncached stream and invalid CLI. No speed claim.
- Independent process review found standard-descriptor collisions; promote pipe
  descriptors above 2 before posix_spawn actions. Seven process tests include
  closed stdio. Worker tests include malformed argv, argparse error exit 2,
  then repeated successful jobs with exact qpos.
- Independent scheduler review found unjoined threads on startup EAGAIN; added
  jthread ownership plus shutdown predicates/guards. Three injected thread-create
  failures exit normally with code 1, without abort or deadlock.
- Parent-only SIGINT baseline drains admitted work, cleans caches and exits via
  signal 2. Native RED left a published source cache; GREEN cleans it and leaves
  no active children or summary. Finished in-flight count may differ with signal
  timing (original 0, native 1 in these runs); neither admits all remaining clips.
  Correspondence-stage cancellation and additional failure scenarios remain to
  be verified; no blanket cancellation-equivalence claim.
- Full-frame original output writing is direct, while the batch original uses
  atomic replacement. Keep separate native writers instead of applying one set
  of symlink/hardlink semantics to both entrypoints. Eight paired publication
  fixtures pass: creation, existing/read-only mode, symlink/hardlink/dangling
  link, destination directory and injected ENOSPC. Failed publication preserves
  the old destination and removes its private temporary file.
- Whole-workflow groups remain 0/10: other sources/models, shared-beta transfer,
  PiPlus preparation, viewer/rendering, remaining lifecycle cases and final full
  timing matrix are still required. These checkpoints do not narrow the mandate.

### PiPlus capture / preparation checkpoint (continuing migration)

- Added native `capture-regions` for the SMPL-X path and `prepare-regions`.
  Capture matches all 16 mapping arrays (including source binding faces/bary,
  robot geometry/body IDs, qpos, selected flags) and report. Preparation matches
  all 13 arrays and audit numbers for 4096 slots / 2368 constrained slots.
  The chained native capture -> preparation run matches 29 arrays / 2 reports.
- Region clipping retains inside-before-clipped triangle order, clipping
  tolerances and arithmetic. Native libspatialindex 2.1.0 uses the same bulk
  construction/intersection ordering; native SciPy KDTree, NumPy argsort tie
  semantics and BLAS reductions preserve projection and face-normal choices.
  Ten random/bounded/box-tie geometry fixtures match bytes in all fields.
- Independent static review found malformed-array OOB risk, invalid geom index
  risk, unchecked audit writes and capture CLI mismatch. Added checks; six
  malformed mapping fixtures match reference failure categories, eight CLI
  cases check required arguments/equal-sign syntax/failure ordering. Explicit
  audit write ENOSPC injection exits with OSError instead of reporting success.
  These tests do not establish equality of every possible malformed input.
- Both capture and preparation execute in separate ELF-only bwrap filesystems
  with exec/open traces, no interpreter/modules. Capture needs a writable copy
  of robot assets because original XML preparation writes a floating-root XML.
- Evidence on 4060: region_capture_parity_1, region_prepare_parity_2,
  region_chain_parity, region_prepare_failures_2, isolated_region_capture_2,
  isolated_region_prepare, region_audit_write_failure under native_full_20261201.
- Not accepted yet: SOMA capture, local configuration helper, rendering,
  large-candidate proximity memory/fallback semantics, full datatype/error
  envelope and all other original workflow branches. Overall full groups remain
  0/10. No final workflow speed claim is made from these functional tests.


### Fixed SOMA and shared-beta checkpoint (migration continues)

- Ported raw USD/BVH metadata, hierarchy/channels, BoneSeed path discovery,
  fixed-body CSC weights, bind-pose inversion, FK and chunked LBS to native C++.
  Actual 3945-frame LAFAN FK and SOMA zero pose match the original; LAFAN FK
  parity does not imply a newly invented 22-to-78 joint skinning adapter.
- Preserved SciPy scalar rotation behavior by disabling compiler sin/cos fusion.
  Earlier fused glibc sincos differed by one ULP on actual BVH angles; no rounding
  tolerance was introduced. Mid/low body assets and six motion chunk/finger
  fixtures match bytes. Ten malformed-input cases fail safely.
- Integrated fixed SOMA source/model metadata into native cold dataset training,
  capture and sequential retarget. A real discrepancy in root/left/right joint
  selection was fixed; 37-frame perturbed motion now matches all 12 final fields.
- Native optional SMPL-X wrap labeling preserves OBJ quad triangulation order,
  nearest-face ordering and majority-label ties. Official asset geometry/labels/
  errors match seven arrays; wrap-enabled 37-frame retarget remains exact.
  General OBJ groups/material/mixed parser envelope is not fully accepted.
- Cold SOMA 256-point / three-epoch / one-source-frame pipeline matches all six
  artifacts and warm reuse. Repeated in ELF-only rootfs with no Python; all six
  artifacts independently compared. Multi-clip direct2, NPZ1 and NPY4 persistent
  worker paths match all result fields, semantic summaries, cleanup and reuse.
- Review caught uppercase direct `.BVH` dispatch and explicit shape dataset
  configurations silently selecting neutral shape. Uppercase capture now matches
  16 fields/report. Unsupported identity shape branches fail before publication.
- Native shared-SMPL-X transfer includes cold binding creation and warm reuse;
  4096 slots and five binding fields match bytes. Full 3945-frame retarget matches
  all 12 final fields. Review caught suffix publication and scalar-ID short-circuit
  differences; regression first reproduced failure, then normal/mismatch/suffix
  cold/warm fixtures passed after fixes.
- Evidence: native_full_20261201/soma_shared_checkpoint.json and component logs;
  repository snapshot docs/native_full_evidence/soma_shared_checkpoint.json.
  MHR identity/procedural, remaining sources, renderer, complete lifecycle/error
  coverage and final timing matrix remain required. Full groups remain 0/10.

### SOMA MHR migration checkpoint (continuing; not final acceptance)

- Added native vendor TorchScript MHR loading, tetrahedral transfer, Laplacian
  blending, USDA public/full rig derivation, sparse joint regression, native
  Warp compilation/launch/cache, skeleton fitting, procedural twist transforms,
  skinning and BONES-SEED template/motion source integration.
- CPU mid/low complete source wrapper: 37-frame functional BVH, chunk sizes
  7/16, fingers preserved/zeroed; six fields exact. Complete G1 retarget on the
  same synthetic fixture: 12 result fields exact, including bidirectional
  selection and LQR. This is not a long real-motion performance benchmark.
- Isolated native-only CPU MHR model cold start and Warp compilation: ten
  output fields exact. Offline kernel regeneration reproduces both checked-in
  source SHA-256 hashes. Seven existing CTest cases pass after integration.
- Original CUDA MHR index_add, sparse CSR joint regression and public weight
  folding exhibit baseline self-variance. Diagnostic deterministic/shared-fit
  tests isolate components only; default GPU complete equivalence remains
  unaccepted. No production deterministic override, fallback or relaxed gate.
- XLO CPU 37-frame source wrapper also passed; shape-only explicit/HOME/tilde
  dataset discovery and null/false/off template capture matched. Full raw
  BONES-SEED G1 37-frame run passed in an ELF-only filesystem with cold Warp
  compilation (12 fields exact). Eight CTest cases pass.
- Remaining input/config branches, rendering, full native deployment and
  final complete-trajectory/batch benchmarks remain open. Broad task checklist
  remains unchecked. Evidence: `docs/native_full_evidence/soma_mhr_native.json`.

### Object interaction and HSI input checkpoint (migration continues)

- C++ object CSV parsing/transforms, OBJ/MJCF surface sampling, source contact
  assignment and appended-object MuJoCo collision model now feed full and chunked
  retargeting. Contact-only, soft penetration and hard-with-slack fixtures match
  all 12 final fields for 37 frames, both full and chunk-size-7 streaming paths.
  The complete 3945-frame G1 soft-contact streaming case matches all 12 fields.
  Its prop is a synthetic 37-row moving box, clipped by the original CSV rule;
  it validates implementation equivalence, not motion quality or speed.
- Review fixes: reject empty template KD-tree indices instead of indexing an
  invalid vector; trim whitespace in original boolean-config string parsing.
  Component regressions and eight existing CTests pass.
- Native Joblib NumpyArrayWrapper payload/alignment and zlib/gzip/bzip2/xz/lzma/
  LZ4 decoding added. Protocols 2–5, C/F arrays, scalar/empty/string arrays and
  endian normalization pass 28 fixtures. LZ4 test uses the system C library to
  frame the same uncompressed Joblib bytes because the reference Python LZ4
  package is absent; it is not a Python-package parity claim.
- HSI flat NPY, HiPHI packed NPZ and GRAIL nested Joblib motion loaders pass six
  13-frame fixtures (nine fields), including alternate shapes/defaults. Native
  object discovery and standard motion export match all 17 ordered fields,
  including metadata JSON escaping and Unicode object paths.
- These HSI functions are not yet a complete pipeline entrypoint. Runtime config,
  dispatch/reuse, automatic convex assets, GRAIL USD preparation, composite racket,
  visualization and broad malformed/legacy envelope remain unfinished. No new
  performance claim; whole-workflow acceptance remains 0/10.
- Evidence: docs/native_full_evidence/object_hsi/. Original reference remains
  native_exact_20261201/repo; tests execute Python only as an offline oracle.

### HSI/HiPHI entrypoint and collision assets checkpoint (migration continues)

- Native `hsi-pipeline` / `hiphi-pipeline` now own argument parsing, sequence
  selection (direct/split/manifest), standard export, runtime configuration,
  build/train/retarget dispatch, shared correspondence selection, final metadata
  patching and result reuse. Five prepare/config fixtures and five metadata/reuse
  fixtures pass. Error messages and wider malformed-input coverage remain open.
- Full 37-frame entrypoint matches all 18 final fields and warm result reuse.
  The cold HiPHI object-asset variant also matches all 18 fields: native OBJ
  loading/processing, convex-component extraction or CoACD C ABI, cache hull
  sanitization, metadata, MJCF generation/validation and retargeting. An isolated
  ELF/assets-only full run with no Python/venv available matches all 18 fields.
- CoACD is pinned to the installed native 1.0.5 library and obj2mjcf 0.0.25 option
  values. Raw convex/nonconvex C ABI outputs match (one/14 parts); whole OBJ-to-
  MJCF tests match mesh arrays, metadata, compiled MuJoCo arrays and warm cache
  preservation (one/19 parts). No change to decomposition parameters.
- Six OBJ processing cases cover plain, duplicate/unreferenced, UV, normals,
  negative indices and repeated multiple materials. Six convex-component cases
  cover disconnected components, triangle/quad hole repair, convex and nonconvex
  meshes. Preserved NumPy's non-stable label argsort; keeping source face order
  was a real mismatch and is fixed.
- Remaining: GRAIL USD/asset orchestration, complete HSI batch and CLI envelopes,
  large OBJ attribute-index fallback and wider parser cases, composite racket,
  remaining input paths, rendering, complete clean distribution and full final
  benchmark matrix. Default GPU SOMA reference self-variance remains gated.
  Whole-workflow acceptance remains 0/10; this is not final completion.
- Evidence: docs/native_full_evidence/hsi_pipeline/. No new speedup claim.

### GRAIL native assets checkpoint (migration continues)

- Added native USD stage traversal/transforms/UV export, winding repair,
  SciPy-compatible matrix-to-quaternion conversion, CSV writing, collision
  preparation, texture localization, asset locking/cache/manifest orchestration.
  OpenUSD 26.11 is compiled without Python; reference TBB native library retained.
- Six text/binary USD cases match OBJ/MTL bytes. Missing `st` retains original
  failure instead of adding a fallback. Four asset cases match geometry files,
  semantic metadata, compiled MuJoCo arrays and warm reuse (including texture).
- Raw Joblib + USD through the complete 37-frame GRAIL G1 entrypoint matches all
  18 final fields. An ELF/assets-only cold run with Python inaccessible also
  matches all 18 fields. This is correctness evidence, not a speed benchmark.
- Native standalone HiPHI object CLI covers selection, custom decomposition
  options, scale, overwrite and validation. Two parameter cases and four invalid
  cases pass. GRAIL standalone command adds persistent native child processes;
  three inputs at 1/2/4 workers match assets/manifest and warm cache behavior.
- Internal launcher selection `grail_mjcf_python` is replaced by native dispatch;
  it is not a runtime Python dependency. Error-envelope, crash/cancellation,
  full HSI batch, remaining raw formats, composite objects, rendering, clean
  release packaging and final complete-trajectory timing remain open. Default
  GPU SOMA self-variance remains gated. Whole-workflow acceptance remains 0/10.
- Fixed an OBJ writer serialization difference (missing final blank line).
  Removed duplicate unreachable HSI command dispatch blocks. Checkpoint review
  and remaining regression checks are ongoing; no full migration claim.

- GRAIL full 3945-frame entrypoint now matches all 18 final fields and result
  reuse. This uses the existing full human trajectory with a synthetic box prop;
  it validates port equivalence, not a new dataset-quality or speed claim.
- Checkpoint review found broken native GRAIL workers skipped manifest recovery
  and failed to terminate surviving blocked children. Fixed both; worker-only
  native process-death injection covers all-worker death and one death plus one
  permanent block, with/without fail-fast. Non-fail-fast preserves prior indexes
  and records every outstanding sequence; fail-fast preserves the old manifest.
- Added complete native HiPHI batch dispatch: metadata discovery/filtering,
  object deduplication/preprocessing, shared correspondence, thread/GPU assignment,
  staged retarget children, result reuse, summaries and cleanup. Two mixed-length
  inputs (37/23) match all final arrays at 1/2/4 workers. Object-only,
  correspondence-only, missing-object failure and dry-run tests pass.
- Native line-based worker/task progress replaces tqdm's terminal presentation;
  original progress protocol and stage-profile records are retained. Review
  corrected missing dry-run command display and unlabelled concurrent logs.
  Enabled progress/profile preserves exact results. ELF-only cold batch with two
  37-frame inputs matches both 18-field outputs, with no Python runtime access.
- Wider malformed/legacy input, batch interruption/crash envelope, other source
  branches, composite racket, visualization and final native distribution/timing
  remain unfinished. No full-workflow group accepted and no new speed claim.

### AdaPT native composite checkpoint (migration continues)

- Added native synchronized NPZ body/racket preparation, composite correspondence
  dataset, AdaPT stage orchestration, rigid racket source binding/normal transport,
  robot-slot contact source, and static correspondence viewer export.
- Preparation: 9 valid cases exact including object-string and numeric scalar
  metadata, null-to-string semantics, reuse/dry-run; one invalid offset rejected.
  Dataset: 3 sampling variants ×35 fields exact. Composite component: Y/Z-up,
  offsets/clipping and selected target subset, 2×21 fields exact.
- Full G1 with existing body motion and synthetic racket: 13 and 3945 frames,
  all 12 final fields exact. A real migration bug was found and fixed: self-contact
  pair enumeration previously excluded part 20, changing constraints and qpos.
  Source positions/normals/targets, selected slots, costs, ground contacts and
  packed self-contact pairs/distances/weights now match exactly.
- Original G1 racket model cold all-stage fixture: 256 sample points, 3 CUDA
  training epochs, 13 frames; 25 artifacts match including checkpoints, result,
  static viewer. ELF/assets-only cold run matches all 25 without Python runtime
  access. Static viewer JSON is semantically equal; binary/array data exact.
- 14 paired stage/force/reuse/dry-run cases pass. Viewer 3×17 artifacts pass with
  None/bool device and string/float epoch metadata. All 8 native CTests pass.
- Original batch.py rejects AdaPT at argument parsing. Native retains this error;
  original default positive stream_chunk_frames is not silently changed. Full
  successful fixtures explicitly use stream_chunk_frames=0 on both implementations.
- Runtime oracle corrected a review suggestion: cost_config.racket is rejected
  by the base validator before the wrapper installs racket; native rejection
  is retained. Review fixed a dangling
  Tensor-size view, and viewer metadata casts. No new speed claim. Whole workflow
  remains unaccepted: NR/FBX and remaining source/model/error envelopes, interactive
  rendering, clean release packaging and final timing matrix remain. Default GPU
  SOMA baseline self-variance remains gated. Continue migration after checkpoint.

### NR raw-source migration in progress

- Native binary FBX document/mesh/skin extraction now matches all 18 fields on
  the existing xuzeyan model. Numeric fields compare bytes; object bone names
  compare values. Offline oracle uses Node 24.22.3 Linux and the pinned original
  Three.js exporter. Native runtime does not invoke Node or Python.
- Ported Three arithmetic and V8 fdlibm sin/cos to preserve Linux Node arithmetic;
  retained upstream licensing. ASCII FBX and broader mesh/deformer cases remain
  unaccepted. No whole-workflow acceptance or speed claim.
- Native NR BVH tracks, bone FK, vertex skinning, bound points/normals/joints:
  seven synthetic Euler channel cases, each 15 fields byte-exact. Includes
  missing tracks, negative frame indices and degenerate triangles. Actual
  5509-frame input sampled at [0,last,-1,1] matches bound points, normals and
  68-joint coordinates byte-for-byte. Full trajectory still needs verification.
- Motion collection routing regression captured: NR root previously selected
  the root-level bone_final BVH as SOMA instead of the motion subdirectory.
  Added native NR root detection, sorted model/motion discovery, stem/name
  aliases and header-only metadata loading. Verification currently in progress.
- Production source setup, correspondence dataset, optimized NR normal transport,
  rendering and final deployment/benchmark matrix remain unfinished.
- NR collection routing: stem/name aliases selected by key or index, all four
  actual-root cases pass. Cold raw-FBX dataset construction now passes four
  center modes (spine1, bbox ratio with curvature weighting, model origin, hips),
  each 31 fields exact. NR vector transport extends synthetic coverage to 16
  exact fields per Euler case. Production uniform-source setup/feature branch
  is implemented; end-to-end retarget oracle is running, not yet accepted.
- NR end-to-end 13-frame test caught a module-default bug: hoi_hsi normal costs
  for arms/forearms/shoulders/upper arms were inherited from base. Captured all
  source slots/normals/joints/targets/selected IDs/point costs byte-exact; only
  normal cost differed (reference 1.776315789..., native 2.359649122...). Applied
  HSI defaults before explicit overrides; end-to-end rerun and existing-module
  regression gates pending. Do not label this fixture accepted until rerun passes.
- HSI module default correction verified: same-output-name 13-frame and complete
  5509-frame existing NR/G1 trajectories now match all 12 final fields exactly.
  An initial test used different output basenames, affecting generated XML path;
  corrected both oracle runs to use the identical destination (no field ignored).
- Cold raw NR dataset -> 3 CUDA training epochs -> 13-frame G1 retarget matches
  all six produced files (dataset, result, final/latest checkpoints and slots).
  Same cold workflow in ELF/assets-only filesystem matches all six; Python/Node
  are unavailable. Trace audit reports no Python access. Existing 8 CTests pass.
- NR stream oracle currently fails in original HSI segmentation loader requesting
  repo/smpl/SMPLX_NEUTRAL.pkl. Stream behavior is NOT accepted from the full-path
  results. ASCII FBX reader is under implementation; actual-model text fixture
  has been verified readable by the original Node exporter before native testing.
- ASCII standard and legacy whitespace Properties70 cases now match 18 fields,
  including canonical NaN bytes after the original JSON boundary. Binary 7400
  compressed and original 7500 regression each match 18 fields. Twelve module
  default/schema/override cases pass (base, HSI, AdaPT ×17/19×override on/off).
- Checkpoint build and all 8 CTests pass. Next: specialized NR wrapper and stage
  semantics, streaming legacy path, broader FBX transformations/deformers/errors,
  remaining model/LAFAN and visualization/distribution gates. Still 0/10 whole
  workflow groups accepted; this checkpoint is not final delivery.

### Dedicated NR wrapper in progress (after b64bb9b)

- Added native nr-pipeline config merge, CLI overrides, suffix/key selection,
  runtime config, stage dispatch, stale-result checks through base compatibility,
  and minimal NR metadata patch. Three config cases match the original exactly.
- Dedicated wrapper cold build/train/retarget matches six artifacts and warm
  reuse. Seventeen stage/force/dry-run/invalid-input cases match behavior (view
  exercised only with view disabled or dry-run; rendering remains unfinished).
- Found and corrected improper cross-entrypoint substitution: NR retarget-batch
  had used full NR uniform setup. It now follows original legacy semantic-label
  dependency checks; actual fixture reproduces missing SMPLX_NEUTRAL.pkl
  AssertionError instead of publishing a false success. Valid small-topology
  legacy NR/SMPL transfer remains an explicit unfinished branch. Added generic
  NR full-vertex path and separate uniform option; further verification pending.
- Dedicated NR wrapper isolated cold workflow also matches all six artifacts;
  runtime Python/Node are unavailable. Sparse categorical transfer now reads the
  raw model_transfer.zip member and CSR/CSC/COO pickle structures natively.
  Twenty-one tests pass, including stored/deflated ZIP, signed/NaN weights,
  duplicates, and cancellation. Stable sorting initially changed 31/128 labels;
  fixed to the pinned SciPy std::sort and duplicate summation order. Broad
  integer/complex and other sparse layouts remain unaccepted.

### SMPL family raw asset work in progress

- Retrieved original SMPL, SMPLH and SMPL-X PKL assets from the user-authorized
  ModelScope revision 75ec396f444f511b958fac5e0fef86d93d35faf9; SHA-256 verified.
  Files remain in the staging deps directory, not the frozen oracle repo.
- Added native SMPL/SMPLH model selection, LBS shape/pose/joint branches,
  CSC/CSR model regressors and bare Chumpy array-state decoding. No interpreter
  or user preconversion. SMPLH retains 16 shape coefficients on the actual
  asset, matching the original warning/behavior; explicit 10-coefficient input
  must retain its original failure rather than silently truncate the model.
- Initial SMPL zero-pose mismatch (~2.98e-8) traced to SciPy CSC.toarray default
  Fortran layout versus native row-major. Preserve original strides to retain
  ATen einsum reduction dispatch. Strict rerun currently pending.
- Offline SMPL oracle alone uses separately installed Chumpy/six plus NumPy and
  inspect compatibility aliases. The frozen original production environment
  still lacks Chumpy and retains that dependency failure. Do not conflate
  this diagnostic oracle with an unchanged-environment success claim.
- Rechecked LAFAN provenance: original measured input was the repository's
  bundled dance1_subject2.npz, not a locally executed BVH-to-SMPL-X converter.
  Root-velocity correlation establishes frame alignment only. Raw BVH fitting
  remains a separate unfinished input-contract gate, not an existing exact
  conversion result that can be assumed reproducible.
- SMPL-family rerun passes 12 CPU and 12 CUDA model cases (zero/random pose,
  batches 1/3). The CSC layout correction restores byte-exact SMPL outputs.
- Dataset oracle passes 11 successful cases ×31 fields plus the original SMPLH
  explicit-10-beta rejection with no published result. Source/model order,
  centers and curvature-weighted sampling included. Three ELF-only cold dataset
  runs (SMPL, SMPLH, raw-PKL SMPL-X) each match all 31 fields; no Python available.
  Eight CTests pass. Reports saved under docs/native_full_evidence/smpl_family.
- Retarget dispatch audit caught another existing asymmetry: non-SOMA/non-NR
  templates use SMPL-X regardless of the dataset model type. Added differential
  test; original completes but native rejected template.type=smpl. Removing the
  extra native rejection, retaining actual SMPL-X dispatch; rerun pending.
- Retarget dispatch rerun passes: configured SMPL and SMPLH template types each
  match all 12 final fields using the original SMPL-X body dispatch.
- Independent checkpoint review found missing sparse-model boundary validation.
  Added required-state/shape/1D-array/pointer/index checks before raw access;
  20 damaged CSR/CSC input tests now exit normally with an error and no result.
  Twelve normal CPU model cases remain byte-exact. Read-only re-review confirms
  the unsafe accesses are guarded and CSC layout remains unchanged.
- This checkpoint still accepts 0/10 whole workflow groups. No speed claim.

### NR legacy streaming and visualization continuation

- Native legacy NR stream now passes 13 frames/chunk 5 and all 5509 frames/chunk
  300 with bidirectional solve: all 12 result fields byte/semantic exact.
  Fixtures reduce the original raw FBX to 5997 expanded vertices and use a
  synthetic sparse label map. These validate the formerly rejected small-
  topology branch, not useful retarget quality or compatibility of the full
  108279-vertex mesh (which original legacy segmentation rejects).
- External lafan_to_smplx pinned at d465aa7202ddc94f2cd557b682854437573e0dca.
  Its unchanged CLI fails in the available GMR environment importing the old
  load_lafan1_file symbol (current pinned GMR exposes load_bvh_file). Original
  bundled dance NPZ did not have a local conversion reference. Raw conversion
  equivalence remains unresolved; do not silently alter converter API/math.
- Began native visualization data preparation: source/robot/ground overlays
  and fixed camera framing. Renderer/UI integration remains unfinished; new
  offline fixture suite is running. No rendering-completion claim.
- Visualization data now passes 24 overlay/camera cases. XML scene normalization
  passes 12 cases, including G1/PiPlus with 26 compiled model fields exact.
- Four EGL render cases pass all defined scene fields. Pixel equality remains
  UNACCEPTED: original-to-original and native-to-native runs differ in a few
  lowest-bit channels. Original mjv_initGeom leaves decorative objtype/objid/
  segid uninitialized; these undefined fields are explicitly excluded from
  the defined-field audit, not represented as an exact full-memory match.
- Native FFmpeg writer passes 114 Fraction.limit_denominator frame-rate cases.
  Differential test caught incorrect forced CRF: imageio plugin passes quality
  None, overriding the lower-level default. Removed quality flags. MP4/AVI/WMV
  at 30 and 30000/1001 fps match encoded files exactly. MKV encoded packets and
  decoded frames match, but container bytes differ also between original runs.
  This does not establish byte-exact MKV containers or byte-exact rendered video.
- Added native view CLI schema (84 declarations), fixed-size nargs parsing and
  native view/pipeline recording routing. Thirteen parser cases and nine
  load/frame-selection/record/error cases match the original; pipeline dry-run
  view works with explicit false overlay flags. Process CTest passes after
  extracting the reusable subprocess library and adding binary pipe writes.
- Independent read-only review found no confirmed important defect in the
  tested render/data/scene/video/process/parser subset. Removed an unused log
  reference getter that could race the stderr reader if read before finish.
  Entry-point integration was intentionally excluded from that review.
- Viewer prop-motion migration reuses native CSV/quaternion conversion and
  retains empty/missing-column -> None semantics. Fourteen numerical cases and
  three absent-motion cases pass byte-exact positions/quaternions/row counts.
  Object mesh insertion and playback integration remain unfinished.
- Interactive UI, multi-result view, source/robot object rendering, all backend
  variants and deployment gate are still unfinished. Whole-workflow acceptance
  remains 0/10, with no new timing or speedup claim.
- Isolated single-result video test now passes: 4/13 frames at 320x240, native
  NPZ-to-MP4 inside bubblewrap with ELF libraries/assets only, no Python runtime.
  strace records exactly native entrypoint and native FFmpeg execs, no successful
  Python/libpython access. This is scoped deployment evidence, not full viewer.
- Entry-point review found geom IDs were not remapped after floor insertion and
  explicit relative default-looking result paths were rebased incorrectly.
  Implemented name remapping for both saved geom-ID fields and schema-based
  default path resolution; targeted regression is pending.
- Targeted geom-ID regression now passes (saved geom 0 -> normalized geom 1
  for robot and ground overlays). Parser rerun including explicit relative
  default-looking path passes 14 cases.
- XML object namespace/freejoint/alpha/scale transform passes eight success
  cases and original missing-worldbody rejection. OBJ conversion passes six
  byte-exact mesh text/bounds cases, including one-vertex BLAS dispatch,
  300 vertices, zero normals, signed-axis conversion and large-scalar promotion.
- XML/OBJ integration passes 12 source/robot visibility and coordinate/frame
  cases: final per-frame qpos and 10 compiled MuJoCo model fields byte-exact.
  HiPHI discovery reuses the existing native metadata resolver; expanded
  integration and actual recording tests are in progress. Object resource
  metadata needed by interactive/Viser UI is not yet migrated.
- Extended object integration passes 18 cases including HiPHI shared metadata
  paths; three representative XML/OBJ/HiPHI cases also complete real EGL/FFmpeg
  recording. Per-frame qpos and 10 compiled model fields remain byte-exact.
  Pixel/container equality of these recordings is not asserted.
- Independent object-path review found existing-file shadowing of later valid
  directory candidates. Introduced a directory-specific candidate traversal;
  seven cases (shadowing, priority, missing, empty, legacy) match the original.
- Full native test targets rebuilt after parser/process changes; all eight CTests
  pass (2.27 s). Optional build wiring now exposes recording only when both EGL
  rendering and native object preparation dependencies are available.
- Checkpoint use and limitations documented in docs/native_view_recording.md.
  Next work continues with multi-result scene/recording and interactive paths;
  this checkpoint does not close any whole-workflow acceptance group.

### Continued native multi-result and window viewers (partial checkpoint)
- All-mode merges XML assets/body/default references, combines per-robot qpos
  offsets, and prepares source overlays natively. Five scene cases match 28
  compiled model fields; six workflow cases match qpos and five source fields.
  Seven success/error cases preserve low-DOF dry-run vs recording behavior.
- GLFW UI state (4 x 84 events), timing (12 x 100 events), panel layout
  (24 cases x 24 drawing commands/12 controls) match offline original callbacks.
  Actual 800x600 Xvfb GLFW first frame is pixel-exact and three-iteration state
  is exact. Shared NVIDIA EGL rerun retains defined-scene equality, but its
  original self-repeat RGB variation is unresolved; no relaxation was applied.
- Native libpng snapshots, bounded recording queue, async FFmpeg writer and
  public GLFW routing implemented. Four deterministic queue traces match;
  three decoded PNG sizes are pixel-exact but encoded PNG bytes differ.
  Actual 2560x1440 interactive snapshot pixels and two-frame MP4 bytes match;
  final state matches excluding wall-clock pulse timestamps. Concurrent queue
  race interleavings and hung encoder shutdown are not fully validated.
- Passive backend compiles official MuJoCo 3.3.7 Simulate directly, preserving
  its UI instead of emulating it. Uses native X11 held-key queries, callbacks,
  camera updates, and playback loop. Six public-entry cases x 20 syncs match
  frame/pause/lock/camera states. Two all-mode cases x 12 syncs match; original
  --all --viewer-backend glfw-ui also uses passive, deliberately preserved.
- Initial Simulate stack allocation crashed; moving this large upstream object
  to heap (as original Python binding does) resolved the crash and all six
  cases pass. No change to MuJoCo source or numerical settings.
- ELF-only filesystem isolation passes for both public window backends, three
  iterations each on isolated Xvfb :199, with no Python/libpython access in
  strace. This does not validate user-display behavior or all capture failures.
- Read-only review found optional GLFW build lacked required PNG dependency;
  fixed target gate and verified PNG-disabled configure omits GLFW targets.
  Passive review found no confirmed important defect; oversized user_scn and
  exceptional RenderLoop shutdown remain review/test boundaries.
- Rebuilt all targets and all eight CTests pass (2.52 s). Evidence is in
  docs/native_full_evidence/view/{all_*,ui_*,glfw*,capture,passive,render}.json.
- Viser/browser-result navigation, all deployment/options, and final full
  trajectory/batch timing remain unfinished. Whole-workflow acceptance stays
  0/10. No new speedup claim.

### Viser native component checkpoint (not full viewer acceptance)

Native wire/HTTP/WebSocket, meshes/scene, overlay data, playback clock, message buffer/replay, playback GUI and camera state components now have differential evidence. See `docs/native_viser_migration.md` and `docs/native_full_evidence/viser/`. GUI includes cross-buffer shared creation props; browser JavaScript is preserved. Public viewer, clip browser, browser capture/recording and standalone delivery are still pending. This does not change the 0/10 full-task acceptance ledger, resolve reference self-variation, or establish a new speedup.

### Integrated Viser single/all viewer and capture (partial checkpoint)

Public single/all routes, unchanged browser asset, delivery/replay, camera handle,
overlay lifecycle and screenshot/recording are now native. Actual WebSocket tests
compare public single (67 initial messages), overlays (75), G1+PiPlus all-mode
(647), camera and 11 controls plus malformed close behavior. PNG/MP4 capture bytes
match; asynchronous GUI comparison explicitly uses final properties. Snapshot and
record concurrency plus pending-render disconnect/reconnect pass. ELF-only capture
suite has no Python/libpython access. Real browser G1 rendering, Next and 2560x1440
snapshot download verified. All targets build and 10 CTests pass (2.59 s).
See docs/native_viser_migration.md for pinned codec versions and exact boundaries.
Result-folder navigation, remaining full-workflow gates and final speed measurements
remain open; this checkpoint does not close the 0/10 whole-task ledger.

### Native result-folder integration and regression

- Implemented folder scan/load/navigation/refresh, shared clip preparation,
  scene removal/GC, bounded snapshot workers, and network URL reporting.
- G1/PiPlus plus three overlays: 13 persistent-state checkpoints exact; initially
  empty folder: 14. Eight folder capture cases also pass in ELF-only isolation.
  GC policy: 120 exact states; scanner: three root cases and 15 boundaries;
  URL formatting: 32 cases including Unicode whitespace (RED then corrected).
- Preserved original failure semantics: failed descriptor load removes current
  scene; subsequent step callback fails but server survives. Preserved deprecated
  folder notification timeout of 3 ms. No behavioral cleanup bundled into port.
- Full build and 11 CTests pass (2.76 s). All-mode 647 initial messages, controls
  and malformed cases pass; GUI 32 cases pass. Shared object preparation matches
  18 cases and 10 model fields; public view nine cases plus pipeline view pass.
- Recording regressions initially lacked the configured FFmpeg path and failed
  spawn; rerun with pinned binary passes. Native release packaging must supply it.
- Remaining full-workflow audit, dependency install bundle, nondeterministic
  reference gates and final full-trajectory timing still open. No speedup claimed.

### Relocatable native dependency bundle and NPZ compatibility

- Added developer-only native install script: relative ELF RPATHs, complete linked
  closure, dynamic cuDNN/NVRTC components, FFmpeg, Warp source/compiler resources,
  USD plugins, browser assets and provenance hashes. No Python wrapper installed.
  Loader self-RPATH mutation caused a startup segfault; retaining original loader
  bytes resolves it. Native FFmpeg/browser discovery now supports install layout.
- Isolated relocation to /opt/umr: six cold CUDA build/train/retarget artifacts
  exact; eight browser capture cases exact; four-frame EGL-to-MP4 success. Missing
  /project in the first viewer harness caused load failure; corrected the isolated
  root directory, without changing viewer behavior.
- Latest bundle completes full 3945-frame G1 raw-SMPL-X preprocessing and 7890
  directional solver calls; all 12 final fields match the unchanged original.
  Traced run timings are not clean performance measurements.
- NPZ RED: extra raw member rejected before reading requested arrays. Ported
  NumPy member alias/last-duplicate semantics and cache np.asarray(bytes) behavior.
  Ten member cases exact; six x 12-array round trips, four object-array cases,
  ten motion/body CPU/CUDA cases (including ignored corrupt members) pass.
  Full build and 11 CTests pass, 2.54 s.
- Raw LAFAN reference investigation: pinning GMR 81ce42e restores the converter's
  renamed load_lafan1_file API. Unmodified converter still fails on GPU due to
  CPU/CUDA tensor mixing. Its original CPU route successfully exports all 3945
  frames with CUDA_VISIBLE_DEVICES empty; this explicit CPU reference is separate
  from default-GPU failure equivalence, not a silent retarget baseline change.
- Full acceptance ledger remains open: final feature audit, remaining source/GPU
  repeatability gates, PiPlus/batch bundle checks, and five-pair speed matrix.

### Raw LAFAN native conversion in progress

- Native float64 BVH reader/FK matches all six intermediate arrays over 3945
  frames and 22 bones against the unchanged converter's pinned GMR dependency.
- Fixed bone-offset mapping initially differs up to 1.33e-15 in float64 poses.
  RED→GREEN by preserving SciPy quaternion cross-product parentheses and
  small-angle expression order; every pose64 byte now matches.
- First centroid conversion fails at model shape multiplication because converter
  supplies 16 betas while the existing native default uses 10. Added an explicit
  constructor beta-count parameter only for this call; existing defaults unchanged.
  Complete converter/output validation is still running; no acceptance yet.

### Raw LAFAN conversion and PiPlus deployment evidence

- Complete 3945-frame SMPL-X and SMPL conversions: five fields each exact.
  Public suffix handling and directory model lookup verified.
- Six Euler orders plus missing final row: seven arrays exact; zero frames,
  unequal row widths and NaN rotations rejected by reference and native.
- Newly converted full G1 motion: all 12 fields exact with matched output paths.
  Existing bundled input differs in translation; it remains the unchanged timing
  baseline. No hidden input replacement.
- Relocated Python-free package: raw BVH conversion five fields exact; PiPlus
  full 5771-frame soccer result all 12 fields exact. Timings were traced, so they
  are excluded from the clean speed matrix.
- Initial body-family regression command mistakenly selected body-runtime instead
  of the model-forward test binary; corrected CPU/CUDA regressions tracked
  separately. Full acceptance and clean timing remain open.
- Corrected body-family regressions: all 12 CPU and 12 CUDA cases exact;
  full build plus 11 CTests pass (2.61 s).

### Final inventory correction: independent character workflow still open

The independent MimicKit character group was not covered by prior NR/SMPL work.
It remains mandatory. Reviewed implementation sequence is in
`docs/native_character_migration.md`: raw PKL/YAML and XML/FK, template/binding,
streamed retarget, then complete pipeline. New native source modules and offline
oracles are in development; syntax checks do not establish numerical acceptance.
The frozen dataset YAML's undefined RMP_ROOT is an explicit failure-equivalence
case, distinct from working PKL/view-motion YAML inputs. No source substitution.

Full G1 warmed timing harness now runs uninstrumented original first, checks
instrumented/original/native artifacts exactly, accounts complete warmup under
initialization and alternates five pairs. It reports total call, trajectory
solve+selection and frame-solver sums separately, plus RSS/PSS and I/O counters.
No rendering or strace in timings. Runs are still in progress; later character
builds are queued after the benchmark driver exits to avoid CPU/GPU interference.
- G1 five alternating pairs completed: all 12 fields exact in all runs. Median
  trajectory solve+selection 79.395→17.339 s (4.58x); full retarget call including
  preprocessing/save 106.224→36.895 s (2.88x). Initialization includes full warmup
  and is separate. RSS/PSS/I/O observer overhead retained equally; OS cache warm.
  See docs/native_warm_timing.md. PiPlus/batch matrix and full migration stay open.

### Current continuation: Character, dataset CLI and storage

- Character raw input, FK, surface binding, sampling, cold dataset/training,
  sequential retargeting and pipeline orchestration are native. Full bundled
  78-frame motion, 4,096 points, 500 epochs matches all four artifacts, including
  a fresh relocated native bundle in an isolated filesystem without Python.
  Ten retarget options/selection cases and component tests are recorded in
  `docs/native_full_evidence/character/`. Zero-quaternion NaN sign lowering and
  missing default self-contact weights were fixed, not tolerated.
- Standalone 33-flag dataset CLI is native. Eleven execution fixtures cover
  available robots and preserve missing-asset failures. Character dataset frame
  conversion/inversion cases are exact. No missing robot was substituted.
- Unicode scalar endian/interior-NUL decoding, Viser same-name replacement and
  noncontiguous array serialization now have differential tests. Native batch
  `--prepare-source-cache-only` routing was added; complete 3,945-frame output
  matches 21 fields including key order.
- Independent read-only source review of e1fce1a..3720568 found no confirmed
  actionable issue in its bounded scope. This is not the final whole-branch
  review; subsequent changes and remaining gates still require review.
- README and feature inventory now distinguish implemented/checked paths from
  release acceptance. Historical 0/10 notes above describe their checkpoints;
  they must not be interpreted as zero implemented workflows. No whole-group
  release acceptance is inferred from these scoped checks.
- Full warmed batch consumer matrix is underway with immutable matched caches;
  four copies of a complete trajectory are explicitly throughput copies, not
  diverse full motions. Cold production-scheduler timing remains separate.
