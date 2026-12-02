# Native delivery and source-contact optimization

The delivery checkpoint `81e90e6` was packaged as bundle9 and verified in a filesystem without Python or the venv. Its cold 256-point / three-CUDA-epoch / 12-frame pipeline produced six artifacts exactly matching the original. Source and installed binary hashes are in [deployment_final](native_full_evidence/deployment_final/). Subsequent optimization has separate provenance.

## What the complete workflow actually costs

One matched observed diagnostic used two different full motions, dance (3945 frames) and soccer (5771 frames), with the same G1/shared correspondence, two CPU consumers and one GPU feeder. Both implementations read raw inputs, prepare new source caches, solve, save and clean caches. Correspondence retraining and rendering are excluded. All 12 result fields per motion match; reuse leaves outputs unchanged.

| Observation | Seconds |
|---|---:|
| Original Python full export | 182.602 |
| Native before this optimization | 68.420 |
| Native after this optimization | 61.450 |

These are single observed runs, not five-trial clean timing or a statistically stable speedup claim. The post-change run reuses the exact original-verified output paths and checks newly generated artifacts, not stale files. [Reports](native_full_evidence/e2e_mixed_diagnostic/) and [post-change validation](native_full_evidence/prepared_source_contacts/full_g1_mixed.json).

The GPU/D2H portion was only about 2.5 seconds per source call. The serial source feeder, with calls of 17.9 and 25.0 seconds before optimization, limited overlap. Writing outputs took about 0.015/0.021 seconds. It was therefore unjustified to prioritize storage or a new QP solver.

QP diagnosis is now explicit: dance used 7918 QPs with 1.181s assembly, 1.372s solver initialization and 5.966s solving; soccer used 11570 QPs with 1.676s assembly, 1.952s initialization and 7.290s solving. These nested stages must not be summed with frame/trajectory totals. Optional profiling preserves arrays exactly in four on/off cases, including the legacy 35/36-variable boundary.

## The change and the exact difference in process

`source_self_contacts` previously reconstructed the same body-part-to-candidate grouping on every frame. `PreparedSourceContacts` now owns the original candidate order and ordered groups once per feature pass. Each frame still performs the same distance operations, same sorting inputs and tie handling, same contact selection and weight calculations. It does not change QP objectives, constraints, settings, precision, warm starts or solver lifetime.

The explicit internal difference is **integer grouping once per trajectory instead of once per frame**. This is a local immutable object, not a global/cross-task cache. There is no new threading. The old public function preserves its original frame-before-parts error-check order.

| Full 3945 source diagnostic | Before | After | Observed time reduction |
|---|---:|---:|---:|
| Self-contact stage |12.458s|9.790s|21.4%|
| Source preparation total |16.499s|13.825s|16.2%|
| Two-motion full export |68.420s|61.450s|10.2%|

## Acceptance

- 241 adversarial prepared-versus-original C++ cases, including ties, duplicate/reversed pairs, NaN/Inf, top-k overrides and interleaved templates.
- Complete 3945-frame source pipeline: all 21 cache fields exactly match the frozen original cache, including dtype/shape/bytes.
- Complete 3945+5771 G1 batch: all 12 result fields per motion exactly match the original-verified outputs; cache cleanup succeeds.
- 13 CTest tests pass. The final review found no concrete P0/P1/P2 issue in the inspected change. Component tests share a factored evaluator, so the independent full original cache/output comparisons are essential evidence.
- Affected PiPlus 5771 full regression: all 12 fields match the immutable original reference; reference hash unchanged. [Evidence](native_full_evidence/prepared_contact_regression/piplus_full.json). Final optimized package provenance is recorded separately.

Original GPU SOMA and NVIDIA EGL self-variation remain explicit acceptance boundaries; this work does not silently change their baseline or relax tolerances. No additional broad audit or full repeated worker matrix was performed.

## Final delivery verification

Bundle10 is aligned with runtime source commit `d23d949`; its isolated cold workflow matched six original artifacts and passed the Python/venv-access rejection check. See `native_full_evidence/deployment_optimized/identity.json`. The final delivery commit only updates offline profile validation and documentation/evidence. All five profile modes passed, preserving original stage names/calls/status/note while explicitly allowing the additional diagnostic stages. Before/after source profiles are archived as `prepared_source_contacts/source_profile_before.json` and `source_profile_after.json`.
