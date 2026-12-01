# Integrate validated native acceleration

Base: feat/piplus-local-region-umr @042e59490e91f4690912951c7757a991c27d7472. Work branch: codex/piplus-cpp-acceleration.

Scope: port validated C++ batch MuJoCo Jacobians, geometry/cache, surface rows, ground constraint batches, float32 source distances, exact no-slack conic assembly, and optional pinned Clarabel0.11.1 Rust ABI. No rejected Warp/reuse/timer/compiler experiments. Core upstream solver/source-contact files are byte-identical to the previously audited versions.

Architecture: scripts/umr_acceleration package with SHA-guarded in-memory frame-function transformation; do not transform main or replace local-region binding hooks. New scripts/retarget_accelerated.py CLI. local_regions/retarget.py gains explicit native/cpp/cpp_core selector with native default. Standard scripts remain unchanged. Build output/CPU binaries/data excluded from Git. Native matrix assembly fallback for conic slacks and unsupported core settings/dimensions preserved.

- [x] Baseline existing tests on4060, verify pins.
- [x] Regression tests first: batch/geometry/surface/constraint parity, source distances, conic hard+soft, hook-preserving installation and backend selection. Include real PiPlus model DOF dimensions.
- [x] Package/CLI/build integration; source-safe platform handling, runtime MuJoCo compatibility, optional Rust dependency.
- [x] Whole suite and full3945-frame G1 sequential comparison on4060 using integrated code; no timing/audit leakage. PiPlus geometry/unit coverage and clear limits if licensed prepared motion assets unavailable.
- [x] Independent code review and documentation.
- [x] Prepare reviewed commit for the new branch; source branch remains unchanged.

Delivery: push `codex/piplus-cpp-acceleration` after final validation.
