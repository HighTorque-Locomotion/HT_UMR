# Dataset quality tooling

Read `../../docs/dataset_quality/STANDARD.md` from the repository root (standard path: `docs/dataset_quality/STANDARD.md`). These tools implement a PiPlus22 / 120Hz flat-ground profile, not a universal robot certification.

- `classify.py --metadata seed_metadata_v004.csv --out annotations/`: official props, conservative semantic scene candidates and cross-legged exclusion. No-object-evidence is not a quality pass.
- `audit.py --jobs jobs.json --xml exact_release_robot.xml --out quality.jsonl --workers 24`: all-frame audit with compiled-model, code and job fingerprints. Requires numpy and mujoco. Resume validates completed input hashes. Corrupt/truncated journals should be recovered explicitly, never silently interpreted as pass.
- `pack.py --jobs jobs.json --xml exact_release_robot.xml --out repository --workers 4`: excludes policy-excluded motions, canonicalizes metadata to relative paths and pickle-free NPZ, preserves qpos bits, verifies each archived payload. Shards are bounded at 5,000 motions or approximately512MiB input (one large motion may exceed the byte target). Internal shard index files are not public artifacts.
- `finalize.py --jobs jobs.json --audit quality.jsonl --out repository --exclusions excluded_crossleg.json`: requires all inputs audited without errors; checks input hashes against packed inputs; generates indices, quality flags, collision lists, event ranges, statistics and explicit training manifests.
- `filter_manifest.py input.csv output.csv --annotations motion_scene_annotations.csv`: applies the annotation selection bit, holds unmatched keys. It does not replace the finalizer's combined kinematic-quality selection.

Job schema: `source_key`, absolute trusted internal `input`, `frames`, `batch` (`strict` or `recovered`), `category`, `crossleg_excluded`, `scene_decision`, relative `archive_path`. These internal input paths must never be copied into public manifests. Raw recovery inputs are trusted outputs of our own solver and contain legacy object-typed joint names; never run this trusted-input reader on unknown downloaded pickle-bearing NPZ. Public canonical outputs require `allow_pickle=False`.

The release orchestrator must add the exact asset bundle, standard snapshot, provenance, source metadata, sample videos, source failure/exclusion records, change notes and release marker. Verify the asset used by audit equals the released asset. Do not publish an incomplete audit or a completion marker before archive/manifest validation. Upload large data to a staging HF branch, preserve the old version tag, and atomically promote the verified snapshot to main.

The unit tests exercise quaternion-sign invariance, invalid-frame/nonfinite rejection, ground intersection and event-range truncation. Release-specific smoke checks must additionally compare previous audit metrics and round-trip an archive with real assets.
