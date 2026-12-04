# Audit name contract regression (2026-12-04)

Tested root-managed build2 `parallel_build/umr-native`; this is not yet final isolated-package acceptance. Reports retain binary and dependency SHA-256 values. No objective, constraints, solver precision, source batch size, or numerical implementation changed.

- `soma37/report.json`: newly rerun original Python versus native with genuine trained A021→PiPlus slots, nonzero identity/scale, official SOMA SMPL-X wrap dependency and CPU source. Existing 37-frame fixture only; not a long production action or action-quality validation. All 12 output arrays, 13 mapping arrays, and two audit JSON documents are exact. Both source_joint_names arrays have dtype `<U18`, shape `(78,)`. Dependencies unchanged.
- `smpl_piplus5771/report.json`: complete existing 5771-frame soccer trajectory versus frozen original Python oracle; unchanged configured CUDA SMPL-X source, batch 60. All 12 output arrays, 13 mapping arrays, and two audit JSON documents are exact. source_joint_names remains an object scalar containing None. Dependencies unchanged. Runtime recorded only as execution diagnostics, not a matched speed benchmark.

The former SOMA mismatch report is retained separately under `independent_pipelines_20261203/boneseed_piplus_identity/retarget37`; these new reports establish the serialization fix without replacing earlier failure evidence.

Remote evidence root: `/home/sunteng/HPXLoco_ht/native_full_20261201/closeout_20261204/audit_names_v1`. Full logs and output/audit artifacts remain there.
