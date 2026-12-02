# Raw LAFAN1 native conversion

Reference converter: `jaraujo98/lafan_to_smplx`, commit
`d465aa7202ddc94f2cd557b682854437573e0dca`. Its dependency API is available in GMR
`81ce42e72d6bb952d81dc8877ec208a8d63b10b3` (before the `load_bvh_file` rename).
The checked-out converter is unchanged. The installed GMR environment uses Torch
2.15.0+cu132. It successfully converts the complete 3945-frame `dance1_subject2.bvh`
on its CPU path (`CUDA_VISIBLE_DEVICES` empty). Its default GPU path fails because
it creates CPU body parameters alongside CUDA inputs; that failure is recorded,
not silently repaired or used as evidence of successful GPU conversion.

The native reader uses double-precision BVH hierarchy/channels, quaternion sign
continuity, forward kinematics and the same coordinate change/units. All six
intermediate arrays match on the complete input. The existing SOMA parser uses
float32 values and different semantics, so this path has its own reader.

The 22-joint LAFAN-to-SMPL mapping applies the converter's fixed bone offsets.
Its float64 pose output initially differed by up to 1.33e-15 because quaternion
composition grouped cross-product subtraction differently from SciPy. Matching
SciPy 1.17.1's cross-product grouping and small-angle series resolves all bits
on the complete motion. No float tolerance was added.

Centroid translation and all five serialized fields match byte-for-byte for the
complete 3945-frame input, for both SMPL-X (16 coefficients) and SMPL (10).
The native model constructor accepts an explicit coefficient count for this
converter; existing retarget call sites retain their previous defaults.

The public entry point is:

```sh
umr-native convert-lafan --bvh-file dance1_subject2.bvh \
  --model-path /path/to/models --model-type smplx --out motion.npz
```

A model root contains the `smplx/` or `smpl/` directory; a model file is also
accepted. Conversion follows the verified CPU reference. No Python runtime or
Python preprocessing is required. Original underscore flag spellings are aliases.
This command ports the conversion, not the external converter's optional Rerun UI.

Six Euler orders and a declared-but-missing final frame match all seven arrays.
Zero-frame input, unequal channel-row widths and NaN rotations are rejected in
both implementations. These cases are not an exhaustive malformed-BVH contract.

The newly converted motion also passes complete G1 retarget comparison: all 12
fields match the unchanged original when both use the same output path (which
also determines the generated robot XML filename). The previously bundled motion
is a different input: translation differs by up to 0.03691256046295166 m. It is
not replaced, and existing benchmark inputs remain unchanged.

An isolated relocated native package converts the complete BVH with no Python or
virtual-environment access; all five fields match. Evidence is under
`docs/native_full_evidence/lafan/`. This checkpoint does not close the remaining
whole-workflow acceptance gates or establish performance improvements.

Constructor regression: SMPL, SMPL-H and SMPL-X, batches 1/3 and zero/random
inputs, CPU and CUDA: 24 cases pass with exact vertices and joints. An initial
harness command selected `umr-test-body-runtime` (a different interface); the
correct `umr-test-smplx` forward test passes. Full build and all 11 CTests pass
(2.61 s).
