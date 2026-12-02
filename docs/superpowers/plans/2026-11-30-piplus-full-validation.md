# PiPlus full trajectory validation

User explicitly requests existing LAFAN1 input, not original BONES-SEED assets.

- [x] Generate config from original PiPlus model/solver settings + current full dance1_subject2 SMPL-X input. Train robot-specific 4096-point correspondence for 500 epochs, CUDA, fixed seed. Capture and prepare using original local-region profile; no G1 slots reused.
- [x] Extend benchmark entry to run the actual local_regions/retarget.py hooks. Regression-test entry selection and preserve all original source pins. Use shared prepared artifacts for native/cpp/cpp_core.
- [x] Attempt full input through original entry and full-trajectory audits for all backends: bindings, source labels, matrices, steps, float64 and exported poses, finite/limits/ground/collision metrics. Diagnose deviations before declaring equivalence.
- [x] Cancel clean full-trajectory timing: all modes fail at frame2080 before completing warmup. Never report prefix timing as full-trajectory speed.
- [x] Render and inspect completed prefix only, explicitly labeled FAILED. Report original infeasibility and accelerator mismatch, record independent feasibility checks. 25 unit tests pass; original source pins unchanged.
- [ ] Commit/push audit fixes and failed validation report on existing new branch.

Outcome: NOT PASSED. Full original input attempted; native/cpp/cpp_core stop at2080/3945. Acceleration divergence also fails equivalence. No solver/constraint relaxation applied.
