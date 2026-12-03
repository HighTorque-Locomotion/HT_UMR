# BONES-SEED identity → PiPlus local-region validation

Main acceptance: `trained_with_wrap/report.json` is accepted. This uses genuinely jointly trained SOMA A021 / PiPlus slots, not a mixture of independently trained correspondences. CPU source computation is fixed for both Python and native. Existing input is a complete **37-frame fixture**, not a production long trajectory.

## Genuine correspondence

`trained/receipt.json` records the new 4096-point dataset (`soma_A021`, `piplus_s_40v`), actual 500-epoch CUDA training, configuration, dataset and final-slots hashes. Identity is nonzero (45 dimensions, max abs 0.2437886), scale is nonzero (68 dimensions, max abs 0.0200531). Dataset source template uses actual MHR A021 identity, and the robot mesh is PiPlus. Existing SOMA dataset had only 256 samples, so no incompatible dataset concatenation was passed off as training input. This is a real native training run, not a claim of Python/native training reproducibility or motion quality.

Remote root: `/home/sunteng/HPXLoco_ht/native_full_20261201/boneseed_piplus_trained_identity_20261203`.
Build/train commands were `umr-native pipeline --root /home/sunteng/HPXLoco_ht/native_exact_20261201/repo --config <root>/config.json --stage build --force-build` followed by the same with `--stage train --force-train`. Environment selected CPU SOMA and existing bundle10 Warp assets, BLAS/OMP1. Training selected CUDA with batch2, epochs500, seed0, original configured optimizer/loss. A diagnostic observation showed 1098 MiB GPU memory, not a measured peak.

## Dependency correction, not schema/profile tuning

Both `combination/` and `trained_without_wrap/` retain failure evidence. Their capture arrays and mapping reports matched, but both original Python and native preparation rejected `No source slots for leftArm; check calibrated source template`.

The cause is explicitly present in Python logs: optional SMPLX–SOMA wrap assets were unavailable, so original code fell back to nearest skeleton-joint labels. That fallback supplies `leftUpperArm/rightUpperArm`, but no `leftArm/rightArm`; PiPlus preparation requires every declared limb group to contain source slots. Thus this environment did not satisfy the calibrated profile's segmentation dependency. It is not evidence that 19-class SOMA is inherently unsupported.

The successful run adds `UMR_SOMA_SMPLX_ASSETS_PATH=/home/sunteng/HPXLoco_ht/native_full_20261201/assets/soma_wrap_verified/SMPLX`, selecting the original supported correspondence-based labeling path. Both OBJ hashes are recorded. The 19-class schema, upper-arm split, PiPlus region profile, trained slots, robot, solver and constraints remain unchanged between the trained runs. No labels were patched, no groups removed, no profile bounds changed.

## Results

- Capture: all **16 arrays** and `mapping.json` exact.
- Preparation: all **7 regions arrays + 6 constrained-slots arrays**, and `region_audit.json` exact.
- Full existing 37-frame prepared retarget: all **12 output arrays exact**, including qpos. Both mapping JSON and source-binding JSON audits exact. Input/dependency hashes unchanged.
- **Outstanding audit metadata defect:** native retarget `audit/mapping.npz` writes `source_joint_names=None` while original Python writes 78 SOMA joint names. Other mapping arrays match. Consequently `retarget37/report.json` retains `accepted=false` for its stricter all-artifact gate, with `retarget_outputs_exact=true`; do not describe every retarget audit artifact as exact. This is a production audit serialization defect in `native/src/retarget.cpp`, not a solved motion mismatch. No production code was changed in this task.

No performance comparison, real-robot validity, or production long-BONES-SEED coverage is claimed. Temporary fixture composition is retained only as diagnostic evidence, never the primary acceptance result.
