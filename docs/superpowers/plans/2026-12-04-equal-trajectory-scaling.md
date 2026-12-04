# Equal-trajectory scaling evaluation

**Goal:** Measure 1-process / 8-process / 8-thread scaling without motion-length or content imbalance.
**Architecture:** Eight byte-identical copies of the complete 3945-frame G1 input; distinct paths, IDs and output names. Preserve the frozen native binary, model, slots, source CUDA batch120, solver and precision. Each case processes all eight copies (31560 frames). Existing diverse-workload validation remains strict; an explicit replica-only benchmark entry validates replica provenance before invoking the existing measurement routine.
**Tech Stack:** Existing native ELF, offline Python benchmark/oracle, Linux taskset and machine lock.

- [x] Create eight independent input files and per-copy original Python references; verify equality of numerical motion fields and unique metadata/output identities.
- [x] Add an explicitly named replica validator/runner. Require content hashes equal to the frozen original, all assets/configs/goldens verified, no input/output aliases, no cached/native output reuse. Retain strict rejection of undeclared duplicate workloads.
- [x] Review protocol and run full workload warmups plus three rotated formal rounds under the same eight CPU affinity entries and single-thread BLAS. No concurrent diagnostics/builds.
- [x] Report total batch wall time, paired speedup, efficiency, per-copy runtime/inflation and completion spread. This is replicated-workload scaling, not diverse-data throughput; page/model-cache friendliness is disclosed.
- [x] Archive evidence and update report; commit/push on the existing branch.

User explicitly requested replicas. This evaluation does not alter production code or the fixed complete-pipeline ownership architecture. The earlier mixed-length result remains valid only for its stated workload.
