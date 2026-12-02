# Historical acceleration selector compatibility

The migration contract still lists `retarget_accelerated.py`. Its `native` selector
means the unmodified Python reference; `cpp` and `cpp_core` install older kernels
whose floating-point order differs from that reference. Mapping all three names
to the new exact default would silently change their results.

Planned native compatibility entrypoint:
`umr-native retarget-accelerated --root ROOT --backend native|cpp|cpp_core -- ...`

- `native`: existing exact native workflow, compared to the unmodified reference.
- `cpp`: original C ABI geometry/Jacobian order, dense slot-cache behavior and
  original surface-target normalization, retaining native full orchestration.
- `cpp_core`: the same older geometry plus the original QDLDL-only core selection
  only when the complete QP dimension (including slack) is <=35, settings match
  defaults with verbose=False, and every cone is Nonnegative/SOC; otherwise use
  the pinned original solver. Construct a fresh solver each time.
  Preserve constructor failure `Clarabel core constructor failed` and map all
  solve failures (including caught panic) to `CoreFailed`. Reuse the original
  locked Rust crate and ABI, rather than assuming a new feature-enabled build
  with a QDLDL selector is equivalent.
- Audit source pair-distance, no-slack CSC packing, soft-slack fallback and
  batched ground rows against the old patches; existing implementations need
  differential evidence even where the operations already match.
- Keep target `einsum` reduction separate from dense-normal axis norm; dense
  point/normal caches are populated independently, Jacobian IDs sorted/unique.
- Default selector is `cpp`; preserve first `--` forwarding semantics.
- Reuse original C++ kernels without Python adapters/AST rewriting. The pinned
  baseline and compiled source manifest replace runtime inspection of Python
  source hashes; no Python source files become runtime dependencies.

Review constraints before implementation: default `retarget`, Character and batch
must remain unchanged. Validate per-kernel, frame/QP and full-motion results against
EACH corresponding old backend, not against a relabeled different algorithm.
Do not claim the old modes are byte-identical to unaccelerated UMR or use their
numbers as the exact default's performance. Backend-specific settings are selected
only by this explicit compatibility command. This plan does not accept an
unimplemented fallback or alter the primary migration baseline.

Read-only review: character_storage_review identified the scope, eligibility and
error gaps above; all are incorporated before implementation. No review test run
is being represented as executed validation.
