# Final relocated bundle acceptance — 2026-12-04

All eight cases passed. Python operates only as offline orchestration/comparison outside bwrap. Numerical tests have finished. Execution diagnostics include strace and cold initialization; they are not performance benchmarks.

| Case | Verified result |
| --- | --- |
| SOMA→PiPlus | Genuine trained existing 37-frame identity fixture: 12 output fields, 13 mapping fields and two audit JSONs exact. CPU MHR, original nonzero shape and official wrap. Not a long production motion. |
| cold workflow | Six dataset/training/retarget artifacts match oracle. |
| G1 | Full 3945 frames, all 12 fields exact. |
| PiPlus | Full 5771 frames, all 12 fields exact; SMPL joint-name None retained. |
| GPU8 | Eight complete motions, 38793 frames; all fields exact, batch120, thread8/source_workers4. Requests77810, batches67744, max batch4; package CUBIN opened. |
| EGL | Four-frame 320×240 video created and decoded; no pixel-equality claim. |
| Viser | Eight protocol/capture scenarios passed. |
| compressed collection | Full 3945 frames, entry42 selected by seq-index1; all 12 fields including logical source identity exact. |

## Initial failure retained

`deployment_final_v1/soma37` failed with `Complete SOMA bind/T-pose assets not found.` The test allowlist omitted the input-side `soma_assets` directory. Identity auto-discovery requires that directory alongside `shapes`; its absence bypassed the identity path. The retry restores that original directory mount only. Production code, model, config, objective, constraints and precision were unchanged. Successful retry plus collection: `deployment_final_soma_collection_v1`. The combined report retains the failed attempt separately.

## Frozen package

Raw build4 SHA-256: `64a7ad35705f25ab52aa3962e424b930e247a78d24493a3d5746ce93a0ed5d45`.
Installed binary after packaging RPATH patch: `8bdb8d26b0b8e94a5660fc992aa1b5a072c163bc505a1de2bfba9e9a4178e2f4`.
Every `bundle_audit/SHA256SUMS` entry passed verification; see `package_verification.log` (localized success messages). Binary hashes remained unchanged per case. Package: `/home/sunteng/HPXLoco_ht/native_full_20261201/closeout_20261204/bundle`. Full numerical artifacts remain remotely; downloaded evidence contains commands, allowlists, logs, traces and comparison reports.

Model/robot/motion assets and host NVIDIA driver are explicit dependencies. Acceptance applies to this host and these inputs, not all platforms.
