# Native Joblib/Pickle collection closeout

Reference: frozen Python repository `66441b7` at `/home/sunteng/HPXLoco_ht/native_exact_20261201/repo`.

Final tested native SHA256: `64a7ad35705f25ab52aa3962e424b930e247a78d24493a3d5746ce93a0ed5d45`.

## Results

- Original six failures reproduced: raw Joblib, outer-zlib Joblib and Pickle, selected by name or index. Python succeeded while the pre-fix native loader rejected the file as an invalid NPZ archive (`red_original_six.json`).
- Final build4 loader: **83/83 passed** (`loader_build4_83.json`), including codecs, outer compression, insertion order, dtype/default preservation, integer/float/bool/bytes/None/NumPy scalar/tuple/large integer keys, mixed signed/unsigned promotion, frame-count coercion, numeric strings, recursive-container rejection and repeated shared rows.
- Final native vs frozen Python full LAFAN trajectory: **3945 frames, all 12 output fields exact**. Collection entry selected by index 1, with an integer key (42) preserved as scalar int64. Includes exact qpos, frame_ids, all metadata and field order.
- Serialized SOMA: **all 37 frames of the existing fixture, all 12 fields exact**.
- Serialized NR: **existing 13-frame regression from a 5509-frame sequence, all 12 fields exact**. This establishes the serialized NR entry point, not complete NR trajectory coverage.

The final three retarget comparisons and actual binary hashes are in `final_build4.json`. All compared arrays required matching shapes and dtype; numeric/string arrays required identical bytes; object metadata required identical Python values. No numerical tolerance was substituted.

## Scope

Production loading uses native C++ Pickle/Joblib decompression and decoding. Python in the evidence scripts is solely the frozen oracle and fixture writer. The serialized SOMA source restores its stored arrays/metadata, rather than reparsing its source path. Serialized NR preserves the original paths consumed by its source pipeline.

These are correctness runs, with CPU source and one numerical-library thread. They overlapped some build/test activity; recorded durations are diagnostic and **not a controlled speed comparison**. Ordinary NPZ/BVH delivery regressions are tracked by the parent delivery suite, separately from this collection-specific evidence.

Raw full outputs and source fixtures remain on the test host in `joblib_collection_full_build2/` and `joblib_serialized_sources_build3/` beneath `/home/sunteng/HPXLoco_ht/native_full_20261201`. Directory names describe their first creation, not the final tested binary; `final_build4.json` identifies the final binary explicitly. Reports/configs/logs and executable fixture scripts are archived here.

## Reproduction

`check_loader.py` accepts `--native`, `--reference`, and `--output`. It writes every fixture and compares the decoded fields against the frozen reference. `full_trajectory.py` prepares the complete LAFAN collection and runs both implementations. `serialized_sources.py` prepares the original SOMA/NR dictionaries, serializes them and runs both public entry points. `final_native.py` reruns the final native binary against the previously saved exact Python outputs. Paths in the last three scripts identify the actual test host and its existing assets.

No production code was changed after build4 for these comparisons. The only post-build script change adds binary/reference hashes to the loader report; the final 83 cases were then rerun.
