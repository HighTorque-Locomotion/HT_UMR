# Native standalone correspondence dataset builder

`umr-native build-dataset --root ROOT ...` accepts the original standalone
`build_correspondence_ae_dataset.py` arguments. All 33 declared flags have native
parsing; 34 argument fixtures match the original. The native implementation owns
SMPL/SMPL-X/SMPL-H template selection, per-family/per-gender seeds, robot sampling,
frame conversion and output metadata. Schema generation is offline tooling.

Eleven execution fixtures cover empty selection, G1, human+G1, PiPlus, mixed
robots and all six additional robot selectors. Available G1, PiPlus, Unitree H2,
EngineAI T800 and Booster K1 assets produce exact arrays, fields and order.
Agibot A2, Fourier N1 and PND Adam Lite assets are missing in this checkout;
both implementations reject these inputs. This is failure-path evidence, not a
successful robot validation. No missing asset is replaced by another robot.

The Character dataset builder is independently checked with identity, axis
permutation, nonorthogonal, near-identity and singular matrices. It preserves
NumPy's allclose shortcut and double-precision inversion before float32 output.

Evidence: `docs/native_full_evidence/dataset_cli/` and
`docs/native_full_evidence/character/character_dataset1.json`.
