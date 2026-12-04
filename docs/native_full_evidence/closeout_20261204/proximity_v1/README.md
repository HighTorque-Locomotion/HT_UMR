# Proximity repair acceptance (build2, 2026-12-04)

This is correctness evidence for the proximity implementation, not a frozen whole-pipeline release or performance benchmark. The motion loader was still being updated separately. No production source/build was changed during this run.

- CPU core 0, CUDA hidden, BLAS/OpenMP threads 1.
- Existing normal oracle: 10 cases, byte-exact fields including candidates/order, projection, normals, clipping, ties and empty input.
- Mock driver: fallback, query chunks/tail, candidate budget boundary, overflow, scalar failure propagation, and RAII allocation accounting passed.
- Dense synthetic input: 512 faces x 128 queries = 65,536 candidates. Normal and injected vector-query-error / candidate-buffer `bad_alloc` results match all 9 oracle arrays exactly.
- Real PiPlus prepare-regions: 4,096 slots, 2,368 constrained. Normal and both injected failures match all 13 arrays across regions.npz/constrained_slots.npz, and region_audit.json content exactly.
- Reduced candidate limit 32,768 bytes: both Python and native reject the first 2,048 candidates with MemoryError and produce no NPZ. This is cumulative-budget rejection, not an unlimited-work fallback.
- Sparse 512-face, 17-query case with limit 24,576 bytes: chunks 3,3,3,3,3,2; all 9 arrays exact. Mock directly verifies chunk sizes; Python oracle records 12 vector calls because candidate queries run twice.
- Input and binary hashes unchanged before/after. See binary_hashes_before.txt and fault/report.json.

Native CLI SHA256: 9610b169cc4afc296106a10ab594468ede4a1a6f9464171ee94b468c4ae1b47f
Proximity driver SHA256: 890687cdcf4984574b069ab7067223c4ae3da4d6f3b6b35cb10c80c6da6b21ef

Limits: controlled one-shot native failure injection; no actual machine-wide OOM or 16 GiB allocation. Python fault injection and C++ bad_alloc target corresponding candidate-query allocation paths, not identical allocator instructions. Native source remains unmodified by injection. Failed scalar fallback and integer overflow are exercised by mock. This does not establish behavior for every possible RTree implementation failure.

Full outputs remain on the test host under /home/sunteng/HPXLoco_ht/native_full_20261201/closeout_20261204/proximity_v1. Local evidence excludes large NPZ outputs and the compiled injector; it retains reports, logs, source/function snapshots, injector source, and explicit JSON comparisons. Earlier RED evidence remains separately under proximity_failure_audit_20261203/results_v2.
