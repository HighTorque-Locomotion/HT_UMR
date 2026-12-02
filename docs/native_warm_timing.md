# Warm full-motion timing: G1 and PiPlus

These are two completed benchmark cases, not completion of the full migration or
batch performance matrix. Machine: i9-12900K / RTX 4060, pinned Linux
libraries. Original frozen implementation versus the new C++/Rust workflow.
Complete unchanged 3945-frame G1 motion, bidirectional warm start (7890 directional
frame solver calls), original objective/constraints/iterations/filter/config.

| Warm measurement | Original median | Native median | Speedup |
|---|---:|---:|---:|
| Trajectory solve and directional selection | 79.395 s | 17.339 s | 4.58x |
| Above per input frame | 20.126 ms | 4.395 ms | 4.58x |
| Whole retarget call, preprocessing and saving included | 106.224 s | 36.895 s | 2.88x |

Five alternating paired trials; original/native trajectory ranges are
79.040–80.329 s and 16.561–17.544 s. Whole-call ranges are 105.831–107.137 s and
36.216–37.191 s. All 12 output fields match the same uninstrumented original
baseline in every warmup and measured trial, including metadata. Both write to
the same pathname so generated robot XML metadata is not normalized away.

Startup plus one full unmeasured warmup is recorded separately as initialization:
original 108.674 s; native 37.162 s. This includes first-use JIT/loading and the
full warmup motion, so it is not a claim about JIT time alone. Subsequent requests
reuse the same process/runtime; no shortened warmup, fresh interpreter per trial,
rendering, strace, deterministic override or solver-setting change.

The offline Python oracle inserts only two timer assignments around the original
forward/backward/selection block and wraps frame-solver calls. C++ adds a passive
profile scope around its production trajectory function. Frame-solver sums are
also recorded but do not stand for the whole workflow. The original block retains
its original progress/reporting work. LQR filtering, loading, preprocessing and
saving lie outside the pure-trajectory block and inside whole-call timing.

Both processes coexist but run requests sequentially; BLAS/OMP threads are one.
An external observer samples RSS/PSS and /proc I/O every 50 ms. Thus timings retain
this matched observer and stage-timer overhead. `read_bytes=0` in these warm runs
means OS page-cache hits, not absent file reads; `rchar` records logical reads.
Initialization does not mean a cold OS filesystem cache. No physical cache flush
was performed. Copies/parity checks occur outside timed intervals.

Evidence: `native_full_evidence/timing/g1_warm_full.json` and
`g1_environment.txt`. Offline reproducibility tools are
`scripts/benchmarks/native_workflow/{warm_reference_worker,measure_warm_full}.py`
and `native/tests/warm_retarget.cpp`; the production runtime does not invoke them.

## PiPlus complete soccer motion

Same protocol, complete 5771-frame soccer motion, original PiPlus local-region
prepared inputs and audits, sequential forward warm start (5771 frame calls).
Every warmup and all five alternating pairs match all 12 fields exactly.

| Warm measurement | Original median | Native median | Speedup |
|---|---:|---:|---:|
| Whole retarget call, preprocessing and saving included | 221.331 s | 67.984 s | 3.26x |
| Trajectory solve | 177.834 s | 39.228 s | 4.53x |
| Trajectory solve per input frame | 30.815 ms | 6.797 ms | 4.53x |

Whole-call ranges: 218.285–224.065 s versus 65.875–68.727 s. Trajectory ranges:
175.295–180.630 s versus 37.226–39.761 s. Startup plus a complete unmeasured
warmup: original 220.615 s, native 67.284 s. No model, objective, constraints,
solver tolerances, iteration counts or output normalization changes.

Evidence: `native_full_evidence/timing/piplus_warm_full.json` and
`piplus_environment.txt`. Rendering is excluded from both tables. The trajectory
column is a stage metric, not an end-to-end speedup. Pure solve time is not the
whole warm retarget call.

The [full warmed batch consumer matrix](native_full_evidence/batch_warm_full_5pairs/) now covers one/four jobs and 1/2/4 workers, five alternating pairs each. It uses four copies of the same full G1 motion, immutable source caches, and the documented pre-continuation binary. Cold raw-input end-to-end export is a separate measurement.

## QP counts for the successful full-motion cases

The unchanged frame loop executes `max(1, frame_iters)` QPs with no early exit;
the first frame of each direction uses `pose_init_iters` when positive. Thus the
successful G1 case (1 iteration, 15 initial) performs
`2 * (15 + 3944 * 1) = 7918` QPs, and PiPlus (3 iterations, 60 initial) performs
`60 + 5770 * 3 = 17370` QPs. These counts are derived from the verified completed
frame calls, recorded configs and fixed loop bounds, not a separately sampled
solver-counter measurement. Failed trajectories must not use this formula for
uncompleted frames.
