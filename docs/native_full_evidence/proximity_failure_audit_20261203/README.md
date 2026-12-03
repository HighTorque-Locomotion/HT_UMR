# Proximity vector-query failure and memory-policy audit

Only final valid `results_v2` reports, logs, injection counters, frozen dependency function source and the small synthetic input are retained locally. Large successful NPZ/region products remain in the remote experiment directory; field-by-field byte comparisons and JSON comparisons are retained here. An earlier wrong region-report path was rejected and is not part of the conclusions.

## Environment and method

RTX4060 host, CPU core0 only, CUDA hidden, BLAS/OMP1. No production source or production binary was modified. Trimesh5.2.2 and its inspected functions are the installed frozen reference dependencies. Original prepare script: `/home/sunteng/HPXLoco_ht/native_exact_20261201/repo/scripts/local_regions/prepare.py`. Native proximity driver and production CLI hashes and frozen input hashes are in `results_v2/report.json`, unchanged throughout.

Synthetic normal load:512 triangles ×128 queries,65,536 candidates (~26MiB using the reference's400 bytes/candidate estimate; this is not measured peak RSS). Nine arrays, including candidate sequence/counts, projection, triangle IDs and normals, match byte-for-byte. Real PiPlus preparation uses the existing4096-slot capture, constraining2368 slots across14 groups; normal native and original Python have13 output arrays byte-identical plus equal JSON audit values.

Offline injector `scripts/benchmarks/native_workflow/proximity_fault_inject.cpp` is compiled as a temporary shared library and loaded ONLY in test subprocesses. Vector-error mode returns one RTree bulk-query error. Allocation mode arms a one-shot real C++ `operator new` bad_alloc immediately after a bulk query reports insufficient candidate capacity; the next vector growth fails. Python injection raises MemoryError at `numpy.empty` inside the original Rtree vector-query allocation. These are controlled allocation/query failures, not genuine system memory exhaustion, and the exact allocation sites differ between the implementations.

## Confirmed missing fallback

| Case | Original Python | Native |
| --- | --- | --- |
| Synthetic bulk RTree failure | success;256 scalar calls over two128-query passes;all9 arrays exact | exit1,RTree intersection failure,no output |
| Synthetic candidate allocation failure | success;256 scalar calls;all9 arrays exact | exit1,std::bad_alloc,no output |
| Real PiPlus bulk RTree failure | success;14 injected errors,2368 scalar calls;all13 arrays and audit JSON exact | exit1 at first query,empty prepared directory |
| Real PiPlus candidate allocation failure | success;14 injected allocation errors,2368 scalar calls;all13 arrays and audit JSON exact | exit1,std::bad_alloc,empty prepared directory |

These two failure classes expose the SAME missing behavior: Python catches failures within bulk nearby-face retrieval and retries scalar intersections; native currently propagates the failure. No change to projection mathematics is necessary to reproduce that recovery contract.

Even without injection, the frozen Rtree wrapper's growing bulk buffer raises a TypeError on these dense inputs (`expected ... integer, got '1024.0'` in the synthetic case). Trimesh's existing scalar fallback handles it, and native's normal path still produces exactly matching results. This was recorded rather than assuming the reference always takes its vector fast path.

## Memory limit is a separate policy, not full recovery

Original `_MEMORY_LIMIT` is16GiB. It has TWO effects in `nearby_faces`:
1. Limit the number of query points sent to each nearby-face query chunk: `max(1, limit // (16 * face_count))`.
2. After each chunk, count accumulated candidate faces and RAISE `MemoryError` when `total * 400 > limit`.

This is NOT a chunked `closest_point` fallback that can finish arbitrarily large workloads. The accumulated output is rejected once the candidate budget is exceeded. The fault recovery around RTree bulk retrieval does not catch that later memory-budget rejection.

A safe branch probe temporarily lowered only the oracle's limit to32KiB: chunk size4, first chunk2048 candidates, explicit MemoryError and no output. No16GiB allocation was attempted. Native source has no equivalent query-chunk/accumulated-candidate policy. Absence of that policy is a SECOND, distinct gap from scalar retry. The lowered-limit probe establishes reference branching; it does not claim an executed same-policy native failure at the real16GiB threshold.

## Scope

This audit establishes the specific failure/recovery mismatch for synthetic proximity and complete PiPlus region preparation. It does not establish recovery from process-wideOOM, persistent allocation exhaustion, arbitrary asset families, or the real16GiB candidate boundary. Reported command durations are diagnostics, not performance comparisons.

Remote full artifacts: `/home/sunteng/HPXLoco_ht/native_full_20261201/proximity_fault_audit_20261203/results_v2`.
