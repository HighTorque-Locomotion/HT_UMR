# Dataset retargeting and release instructions

For any dataset retargeting, quality review, training-manifest generation or release task, first read [the versioned quality standard](docs/dataset_quality/STANDARD.md) and [versioning policy](docs/dataset_quality/VERSIONING.md).

- Use final stored trajectories, the exact released assets and all frames for the implemented checks. Do not infer collision freedom from solver settings or success.
- Preserve `not_assessed` and `error`; neither is a pass. State the collision-model/visual-mesh and kinematic/dynamic limitations.
- Keep strict, recovered, failed and policy-excluded records distinct. Source keys must be unique. Do not publish failed prefixes as complete motions.
- Apply release-specific exclusions and scene requirements before building default training manifests. Never silently delete source data or rewrite old release tags.
- Save standard/config/asset/code/input hashes and per-motion evidence. Validate archives before publishing the release completion marker.
- Use bounded worker counts and memory; resume only matching audit fingerprints. Do not run unbounded parallel retargeting.
- Put reusable code/standards in this repository; copy the exact standard, audit outputs, manifests and user-facing limitations into each HF release. Do not commit datasets, credentials or large experiment artifacts here.
