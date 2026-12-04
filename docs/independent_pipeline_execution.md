# Independent complete trajectory pipelines

Latest final-build comparison: [2026-12-04 closeout](native_delivery_closeout_20261204.md). Three complete rounds on eight motions / 38,793 frames: one process median288.525s, eight independent processes59.340s (median paired4.871×), eight independent threads116.699s (2.466×). All output fields and ownership/source-batch checks passed. The [previous serial comparison](independent_pipeline_serial_comparison.md) and measurements below remain historical evidence.

This mode implements static trajectory-level parallelism. Before execution the pending ordered manifest is divided into contiguous equal-count lists. With 800 tasks and 8 workers each worker owns 100 tasks. The difference is at most one for uneven counts. Workers never steal tasks or hand source arrays to another worker.

Each worker executes the original full source computation, sequential frame solver, filtering and atomic save for each owned trajectory. Process mode uses persistent `pipeline-worker` children; thread mode calls the same native job entry inside private threads. The parent prepares immutable correspondence/config metadata, supervises workers and writes results. There are no source producers, shared ready queue or cross-worker source cache.

## Configuration

```json
{
  "batch": {
    "execution_architecture": "independent",
    "cpu_executor": "process",
    "workers": 8,
    "retarget_cpu_threads": 1,
    "retarget_gpus": "0",
    "skip_existing": false
  },
  "retarget": {
    "decoupled_source_preprocess": false,
    "smplx_batch_size": 120,
    "smplx_batch_size_max": 120
  }
}
```

Overlay the fragment on an existing motion/robot configuration after removing staged-source options. Use `cpu_executor="thread"` for threads. Set BLAS/OpenMP environment thread counts to 1 before launching; preserve the original source device. CUDA source remains CUDA even for CPU numerical solvers. Threads cannot independently change process CUDA visibility; the current supported CUDA configuration is one visible GPU. An omitted process selector preserves inherited visibility. Unsupported source ordinals are rejected.

Active staged source/cache options and explicit independent-mode batch feeder/cache-budget settings are rejected. Passive inherited defaults cannot enable shared stages and may remain unused. Existing `staged` mode remains available for compatibility and is not the implementation of this architecture.

## State and reporting

`pipeline_assignments.json` is published before worker startup. `batch_summary.json` records each task's owner, order, worker identity, elapsed time and actual SMPL-X batch audit. Set UMR_BATCH_PROFILE=1 before launch to additionally retain nested per-task profiles; formal timing disables this optional profiling. It also records setup and worker execution wall times. External whole-command wall time includes startup and final cleanup; do not sum nested profile times or confuse worker aggregate time with elapsed batch time.

The shared job entry uses `reference_full_source=true` to preserve original source numerics while retaining atomic output publication. Every call resets/restores floating-point state and owns its profile/log state. A persistent worker does not yet imply persistent model/buffer reuse: task-local models and numerical state are reconstructed, preventing cross-trajectory warm-start leakage. Cross-task model reuse is not claimed.

Process task failures are recorded and subsequent tasks remain with that worker; a dead child may be restarted without moving its remaining assignment. Thread failures caught as exceptions remain local to the task, but fatal native failures affect the entire process. Cancellation stops new tasks; process in-flight calls drain while thread calls cooperate at existing cancellation boundaries. These are explicit execution differences, not claims of identical fault isolation.

## Validation status

Design reviewed before implementation, followed by cross-review of dispatcher and shared numerical entry. Static800/8,803/8,3/8,0/8 and invalid worker counts are unit tests, not800 actual trajectory benchmarks. Full trajectory evidence and accepted performance results will be recorded here after completion. No speedup claim is made from preliminary execution.

Known limits: fatal thread-creation/resource exhaustion may exit without final accounting after joining started workers; no exhaustive resource-failure recovery claim. Empty pending lists retain requested empty worker slots. Count balance does not imply equal frame count or equal elapsed work.

## Completed acceptance evidence

- Linux Release build and 18/18 CTest passed; explicit CLI0 rejection was subsequently rebuilt and the actual batch dry-run/configuration gate passed.
- Full 8 G1 motions, 38,793 frames, two process workers and two thread workers: each worker owned four complete motions (`[1,2,3,4]`, `[5,6,7,8]`). Both modes matched all 12 original-Python output fields bitwise and passed batch120/no-hidden-shrink audits and persistent PID/TID ownership. Input/runtime hashes were unchanged. These were acceptance warmups, not repeated formal performance samples. Observed whole-command times179.161s/186.739s are retained only as diagnostics. Evidence: [two-worker full8](native_full_evidence/independent_pipeline_20261203/full8_two_workers/report.json).
- Actual persistent process failure→A→A four-frame protocol probe passed: the same child survived the invalid request, both valid outputs were bitwise equal in12 fields, profiles did not accumulate, source batching and identity passed, and no partial output remained. This is explicitly a short recovery probe, not a replacement for full-motion validation. Evidence: [recovery](native_full_evidence/independent_pipeline_20261203/recovery/report.json).

The first 8-process acceptance attempt failed: Linux host OOM killed one worker; seven complete outputs matched and one was missing. Its 85.116s observation is **not** a successful full-workload time. See [failed report](native_full_evidence/independent_pipeline_20261203/process8_oom/report.json) and [kernel evidence](native_full_evidence/independent_pipeline_20261203/process8_oom/kernel_oom.txt). A reviewed follow-up releases redundant full-mesh tensors/vectors earlier, keeping the same coordinate transform, source batch and numerical calls. Retest results below determine acceptance; no hidden concurrency or batch reduction is allowed.

## Final eight-worker comparison

The storage-lifetime patch passed both complete8-worker paths. Each configuration had one complete-workload acceptance warmup followed by **one measured run** on the same final binary and frozen inputs, with CPU affinity0,2,4,6,8,10,12,14 and BLAS/OMP1. All four runs matched8 motions ×12 fields, original source batch120 with zero OOM/probing, immutable ownership, and unchanged runtime/input hashes.

| Complete pipeline executor | Whole-command seconds | Amortized ms/frame | Frames/s |
| --- | ---: | ---: | ---: |
| 8 processes | 63.660649 | 1.641034 | 609.3717 |
| 8 threads | 118.781200 | 3.061924 | 326.5921 |

Boundary: new native process start through worker initialization, source computation, retargeting, filtering, atomic save, cleanup and exit. No rendering or fixed BVH→SMPL-X dataset conversion. Source computation remains CUDA in both rows; the executor label is not a claim of CPU-only source processing. Optional nested profiling is off. System page caches were warmed, frequencies were not locked. This is a single paired observation, not a five-round stable speedup and not a comparison against old Python/staged versions. The earlier two-worker validation used the pre-lifetime-patch binary and is not mixed into this table. Multiworker ms/frame means aggregate amortized throughput, not one trajectory's frame latency.

Eight-process execution used8 distinct children; eight-thread execution used8 distinct threads in one parent. Each worker owned one motion in this workload. Sequential multi-motion ownership is separately established by the two-worker test;800 actual motions and32-motion final-code production throughput were not measured in this task.

Evidence: [final full8 report](native_full_evidence/independent_pipeline_20261203/full8_lifetime/report.json). Final numerical binary SHA256: `44965794c32bf67c3c9eded83a55bcd27fae4e852a4fa7a066a39a946a73acb6`.

## Separate memory/profile diagnostic

A further complete8-process run enabled per-task profiles and sampled the native process tree every0.5s, outside the timing table. It again passed all12 fields, ownership and source-batch audits. Sampled peak complete PSS was **25.52 GiB** and summed RSS27.60 GiB;9 process lifetimes were observed (parent plus8 workers). Sampling may miss brief peaks and RSS double-counts shared pages. GPU memory was not sampled. The31GiB host therefore still has limited headroom for longer inputs; this establishes acceptance for the tested motions, not an arbitrary-length memory guarantee. No measured before/after RAM reduction percentage is claimed, since the earlier run terminated through OOM.

Evidence: [resource samples](native_full_evidence/independent_pipeline_20261203/resource_process8.json), [diagnostic output validation and profiles](native_full_evidence/independent_pipeline_20261203/resource_process8_validation.json), [latest18/18 CTest](native_full_evidence/independent_pipeline_20261203/ctest_latest.log).

Implementation commit: [6c504a3](https://github.com/HighTorque-Locomotion/HT_UMR/commit/6c504a3). Branch: `codex/independent-pipeline-workers`. No main PR/MR was created.

The final storage-lifetime binary also passed the four-frame persistent-worker recovery probe again: [latest recovery](native_full_evidence/independent_pipeline_20261203/recovery_latest/report.json).
