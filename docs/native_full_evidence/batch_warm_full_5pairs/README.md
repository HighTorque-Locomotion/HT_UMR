# Full-motion warmed batch throughput

Measured on the pinned i9-12900K / RTX 4060 host. The CPU consumer benchmark uses immutable prepared source features; GPU preprocessing is excluded. Each worker first completes an unmeasured full-motion warmup. Five alternating original/native pairs per case; all 12 result fields match the unmodified original golden in every warmup and trial. No rendering.

Four jobs are four copies of the same complete 3945-frame G1 motion, not four diverse motions. Wall time includes request dispatch, cache reading, binding, solving, filtering and output publication. It excludes worker initialization and the full warmup, which are separately recorded in report.json. No page-cache flush.

| Jobs | Workers | Original median (s) | Native median (s) | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 1 | 83.345 | 18.335 | 4.546x |
| 4 | 1 | 331.865 | 73.503 | 4.515x |
| 4 | 2 | 172.280 | 37.652 | 4.576x |
| 4 | 4 | 91.351 | 20.249 | 4.511x |

Provenance: the native binary was built before the subsequent BONES-SEED, legacy selector, metadata and CLI continuation changes. Its SHA-256 is preserved in native_binary_sha256.txt. These measurements must not be silently relabeled as a benchmark of a later binary. Original reference: frozen 66441b7; native source checkpoint: 463c838.

Harness: scripts/benchmarks/native_workflow/measure_warm_batch.py and warm_batch_reference_worker.py. Full raw workflow and mixed-motion correctness are separate acceptance gates.
