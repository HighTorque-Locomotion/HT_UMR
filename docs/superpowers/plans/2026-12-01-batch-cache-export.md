# Batch export: memory-mapped source feature transfer

Existing batch pipeline shares correspondence and persistent GPU preprocessing workers, but each CPU worker eagerly loads all NPZ source arrays before chunked solving. Preserve the retarget algorithm and existing NPZ default. Add explicit `--source-feature-cache-format npy` / retarget config equivalent for decoupled preprocessing, storing each numeric/string array as NPY with an atomic manifest-directory publication. Load read-only mmap arrays; existing advanced indexing loads only requested chunks. Reject pickle/object payloads and invalid manifests. Use unique per-run directory paths; clean successful task caches, preserve failures for diagnosis. No claim of throughput gain until measured.

- [x] RED tests: exact arrays/dtypes, read-only mmap, legacy NPZ, incomplete write cleanup, malformed manifest, task cleanup handling files/directories.
- [x] Implement cache I/O helper and integrate writer/reader, CLI/config selection, unique directories and cleanup.
- [x] Local regression tests and controlled I/O/RSS comparison with equal arrays and chunks. Full remote batch validation pending current SSH availability; no altered PiPlus solver or local-region semantics.
- [x] Document limitations and benchmark method/results; review actual diff, commit verified work on current branch.

Validated full3945-frame G1 bidirectional export against original code; all exported arrays identical except output-derived XML filename. 36 tests:23pass/13optional-native-skipped. Remote4060SSH timed out twice; do not claim multi-job throughput improvement.
