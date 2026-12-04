# Native workflow delivery closeout implementation plan

> **For agentic workers:** Use subagent-driven development for isolated fixes, root integration and a final independent review. User has approved implementation; do not request plan approval again.

**Goal:** Finish the previously authorized native migration, independent CPU pipelines, existing single-process GPU batching route, deployment and matched final evaluation.

**Architecture:** Preserve the frozen Python 66441b7 workflow and numerical sequence. Fix four confirmed implementation gaps in isolated source files, then build one final artifact for regression, isolation and measurement. CPU workers own static complete-trajectory lists; the GPU route retains its existing explicitly selected mixed CPU/CUDA execution and is never described as an all-GPU solver.

**Tech Stack:** C++20, Rust Clarabel, pinned ATen/LibTorch, MuJoCo, OpenBLAS, Trimesh-equivalent native proximity, CUDA Driver/CUBIN, Boost and native storage libraries.

**Spec:** User-approved seven-item closeout in this conversation; compatibility findings in `docs/native_compatibility_audit_20261203.md`; pipeline contract in `docs/independent_pipeline_execution.md`.

## Global constraints

- Work on existing `codex/independent-pipeline-workers`; preserve unrelated untracked Warp evidence.
- YAML boundary compatibility explicitly deferred. No terrain, whole-trajectory optimization, precision/constraint/solver changes.
- Existing Python is offline oracle/benchmark tooling only. Production must run without Python.
- Keep native exact output gates on deterministic inputs. Quantified small SOMA GPU repeatability variation is not a missing feature or reason to force deterministic algorithms.
- Historical cpp/cpp_core outputs remain separately identified; do not relabel their drift as exact original behavior.
- No main merge or PR. Commit and push feature branch after actual checks.
- One owner for remote builds; no artifact mutation during formal timing. Initializations/warmups outside pure timing, raw end-to-end time includes initialization. No rendering in timing.

## Review focus

- Multiple motions in one compressed file: insertion order, named/index selection, defaults and errors.
- Proximity batch error or allocation failure: release temporary storage and retry scalar queries; preserve candidate order.
- Large query count/candidate budget: original chunk limit, cumulative refusal, arithmetic overflow and empty inputs.
- Repeated tasks per worker: task-local state, failure then success, immutable ownership and no skipped output.
- Packaged runtime: dynamic libraries/CUDA CUBIN/resources; cold source/model load without Python, fresh output and dependency hashes.

## Task 1: Motion collection compatibility

Files: native/src/motion.cpp; existing native pickle/joblib storage; tests and offline comparison script.
- [x] Reuse six failing original/native collection cases; extend defaults/order/bad-key/bad-index and supported compression.
- [x] Connect native collection decoder to public source selection without changing NPZ/BVH/directory semantics.
- [x] Run component comparisons and an actual full-motion retarget from collection input; compare all result fields to original.

## Task 2: Proximity recovery and memory policy

Files: native/src/proximity.cpp, native/include/umr/proximity.hpp, native/tests/proximity.cpp; existing fault injector/oracle script.
- [x] Reproduce recorded failures; preserve original scalar fallback for failed vector queries and allocations.
- [x] Implement original 16 GiB query chunk/candidate accounting policy; safely test smaller explicit component limit, without a production environment override.
- [x] Check normal/ties/empty/tail results and PiPlus region preparation under both fault classes, all arrays and JSON.

## Task 3: Audit names

Files: native/src/retarget.cpp; BONES-SEED/PiPlus retarget comparison.
- [x] Preserve actual source names in mapping audit, including original null behavior when unavailable.
- [x] Re-run full 37-frame identity-aware fixture, final outputs and all audit artifacts; check ordinary SMPL/G1 null-name case.

## Task 4: Integrate and freeze

Files: native/CMakeLists.txt if required; feature_contract.json; final evidence ledger.
- [x] Integrate all fixes, compile all enabled targets, run CTest and component regressions.
- [x] Review source changes independently. Fix substantive findings and rerun affected tests before artifact freeze.
- [x] Capture final source/binary/library/CUBIN/input hashes. Reconcile 22 primary entrypoints and auxiliary preparation/worker commands against actual execution evidence; retain scoped historical evidence only when source path is unchanged.
- [x] Re-run affected workflows using current artifact, including full G1/PiPlus and source-family/interaction fixtures. Fix observed gaps; do not convert untested cases into supported claims.

## Task 5: Deployment

Files: native/packaging/install_bundle.sh, packaging/README.md and isolated test drivers.
- [x] Produce a fresh relocatable ELF-only bundle with required resources and manifest, including selected GPU operator CUBIN.
- [x] Run cold build/train/retarget, full G1/PiPlus, repaired collection input and viewer/capture checks under the no-Python filesystem allowlist. Preserve logical output paths for metadata comparison.

## Task 6: CPU/GPU acceptance and timing

Files: existing measure_unified_backends.py, measure_independent_pipelines.py, measure_parallel_backends.py, measure_production_parallel.py; case manifests and reports.
- [x] Revalidate final independent process/thread workers with multiple distinct complete trajectories per worker (8 motions with 2 workers), plus failure/recovery and static allocation.
- [x] Evaluate complete 8-motion workload with independent process1/process8/thread8 under same CPU budget/source settings; one complete warmup and 3 rotating formal rounds. Report whole export wall time, not per-frame kernel latency.
- [x] Revalidate existing single-process multi-trajectory CUDA batch route on full motions, mixed lengths/tails and allocation bounds, with actual aggregation counters. Include CPU peer baseline; no claim that FK/QP are on GPU.
- [x] Run final same-protocol Python/cpp/cpp_core/native full G1 comparison: full warmup then at least 3 rotating pairs, initialization separate from pure solve and save/total boundaries. Original and native exact, old backend drift disclosed.
- [x] Separate resource diagnostics from timing. Retain previous MPS/candidate rejection evidence rather than repeat rejected research; no GPU speed claim unless measured improvement.

## Task 7: Deliver

- [x] Publish one final Chinese report: implemented behavior, changes, actual limits, matched results, deployment/usage commands, evidence links and exact artifact identity.
- [x] Update stale completion/defect claims, commit explicit scope, push current branch and verify remote HEAD.

## Self-review / rulings

- Approved work is fixed-scope completion, not a new design requiring another approval.
- A prior 2-worker/8-motion acceptance already covered sequential ownership, but predates final numerical binary; rerun on final build instead of claiming it never existed.
- GPU production path is currently hybrid and slower than CPU in prior tests; acceptance means correct usable supported route, not inventing an all-GPU optimizer or promising a speedup.
- Existing clean four-backend driver reports initialization and pure time; save-inclusive external request time must be kept separately, not derived by summing overlapping stages.
- New failures become concrete fixes only if within original migration contract; document original defects without silently repairing the reference algorithm.

## Execution checkpoint

- build4 compiled all enabled targets; CTest 19/19 passed. Component proximity and audit-name fixes passed build2; final build4 isolated regression is running.
- Collection loader: build2 49 cases and build3 72 cases passed; build4 adds integer coercion/type-promotion review fixes. Final boundary and serialized-source reports are pending.
- Independent review closed two parser findings and expanded host-driver exclusion.
- Initial packaging rejected an already-patched FFmpeg from bundle10 due to conflicting libm; fresh imageio FFmpeg v9.0.2 source binary assembled successfully. Failure evidence retained.

- Final build4: 83 collection cases; 3945-frame collection, 37-frame serialized SOMA and 13-frame serialized NR public retarget outputs exact. Eight final isolated bundle cases passed.
- Final acceptance: same-worker failure recovery, process2/thread2 each owning four full motions, and CPU/GPU32 complete 193271 frames all passed; production artifact hashes unchanged.
- Four-backend three-round timing completed: Python79.9545s, cpp26.0118s, cpp_core25.7070s, native12.8771s pure medians. Independent CPU and CPU/GPU timing matrices are running serially.

- All four timing stages completed with unchanged artifacts. Independent CPU median totals: 288.525s/59.340s/116.699s (1process/8process/8thread). Cached GPU slower; full-source GPU paired0.983x. Three resource runs completed with exact outputs. Final report and evidence are ready for commit/push.

- Published implementation/evidence commit `8cb957af5be67b40cf59ed7144e262d334d3278e`; origin branch HEAD independently queried and matched. Final aggregate validation is `docs/native_full_evidence/closeout_20261204/final_validation.json`. Only the user-deferred YAML compatibility item remains outside this closeout.
