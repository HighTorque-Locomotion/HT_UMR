# Character workflow migration: implementation in progress

This independent entrypoint group was still absent during the final inventory
pass. SMPL, SOMA and NR coverage does not establish character coverage.

Implementation order and review:

1. Port raw MimicKit PKL/YAML selection and raw MJCF hierarchy parsing. Preserve
   first-root-body traversal, default joint rules, joint offset assertions and
   float64-to-float32 conversion. Do not substitute MuJoCo compiled kinematics:
   MimicKit merges three hinges into an exponential-map spherical joint.
2. Reproduce CPU ATen quaternion operations and FK, including normalization,
   operation ordering and the small-angle cutoff. Differential test full bundled
   spinkick plus fixed/hinge/spherical and malformed XML fixtures before use.
3. Port surface-template extraction, binding and body-name remapping. Preserve
   float32 NumPy matmul/einsum grouping, frame conversion, normal transport and
   15-part sampling/cost rules; reuse validated native geometry primitives only
   where the actual original helper is shared.
4. Port the character retarget argument/config path and sequential streaming
   loop. Keep its own heading, scale, ground alignment and output fields; do not
   redirect to SMPL behavior merely because the frame solver is shared.
5. Port build/train/retarget/view orchestration and test complete cold/warm runs,
   all options and original failures. Add isolated-package coverage and inventory
   evidence only after differential tests pass.

Known reference defect: dataset YAML calls `path_relative_to_or_none(file,
RMP_ROOT)` but RMP_ROOT is undefined in the frozen character helper. Preserve that
failure after the first valid file loads; do not silently repair the reference.
View-motion YAML redirect and direct PKL are separate supported paths.

These are implementation gates, not completed acceptance or a reduced task scope.

## Verified implementation

The public `character-pipeline` and `character-retarget` commands now own raw
PKL/YAML/MJCF loading, MimicKit FK, mesh binding, dataset construction, native
training, sequential retargeting and cache orchestration. They reuse the native
viewer transport for the pipeline view stage. Python checkers are offline oracles.

On the pinned 4060 host, the full bundled 78-frame spinkick with 4,096 sampled
points and 500 training epochs matches the frozen original in all four published
artifacts: dataset, model checkpoint, learned slots and retarget result. Cache
reuse preserves bytes and mtimes. The separate 256-point/two-epoch smoke test
also exercises periodic/latest checkpoint publication (six artifacts).

Component evidence covers 19 collection cases, 47 argument cases, eight joint
fixtures, surface coordinate conversion, segment sampling/contact ties, and five
character dataset matrix cases. Numerical comparisons use dtype/shape/bytes;
malformed joint and singular matrix cases currently establish rejection by both
implementations, not identical exception text.

Full-motion retarget differential cases cover default, chunks of 1 and 17,
direct normals, no ground alignment, ground anchors plus self contacts, disabled
projection, explicit heights and disabled floating root. A separate 35-frame
slice checks selection. The contact test caught a missing default all-one weight
vector; the zero-quaternion test caught scalar reverse-subtraction lowering.
Both were fixed to preserve original operations, without changing tolerances.

Evidence: `docs/native_full_evidence/character/`. These results establish the
listed paths; remaining dynamic configuration branches remain release gates.

The latest native bundle also passed a fresh isolated cold run with Python,
site-packages, development scripts and venv absent. All four full 4,096-point /
500-epoch artifacts match the original. The first isolation attempt made robot
assets read-only and failed when the workflow wrote its modified MJCF; the final
fixture gives a private writable robot asset copy, preserving the original
behavior. The allowlist and runtime log are retained beside parity evidence.
