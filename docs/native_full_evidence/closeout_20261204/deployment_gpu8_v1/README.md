# GPU eight-motion isolated acceptance — prepared, not executed

Production `umr-native batch`, original raw_production_source_thread_8 robot config, inventory and golden manifest; GPU settings reused from final_matrix/raw_confirm/round-1-gpu_8/batch.json. Only CUBIN path changes to `/opt/umr/share/umr/cuda/normal_jacobian.cubin`. Solver threads 8, source threads 4, source batch 120, one GPU stream, normal Jacobian aggregation capacity 8/wait 100us. Existing CUDA SMPL-X source is preserved.

Input/resource paths are explicitly allowlisted. No development code, Python environment, or golden outputs are mounted. Fresh robot writable copies isolate cache writes. Comparison and report scripts execute outside bwrap.

Acceptance requires all eight full outputs/fields exact against hashes of frozen golden files, exact output coverage, source batch audit 120 with no OOM, 8 successful jobs, observed thread/source worker contract, nonzero GPU counters with requests > batches and max batch > 1, per-stream totals, actual packaged CUBIN open, and no native worker execs. Existing syscall trace retains evidence; thread executor contract plus no worker exec does not constitute a comprehensive fork-only syscall census.

Prepared-only validation and Python syntax checks passed. No runtime or speed claim yet. Waiting for final bundle. Remote workspace: closeout_20261204/deployment_gpu8_v1.
