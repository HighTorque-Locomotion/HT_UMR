"""Build the pinned upstream Clarabel core; record artifact/source fingerprints."""

import os, shutil, subprocess, time, json, hashlib, platform
from pathlib import Path

R = Path(__file__).resolve().parent
C = R / "clarabel_core"
env = dict(os.environ)
cargo = shutil.which("cargo", path=env.get("PATH"))
if not cargo:
    raise RuntimeError("Rust cargo is required to build this optional backend")
t = time.perf_counter()
subprocess.run(
    [cargo, "build", "--release", "--locked", "--manifest-path", str(C / "Cargo.toml")],
    env=env,
    check=True,
)
elapsed = time.perf_counter() - t
files = ["Cargo.toml", "Cargo.lock", "src/lib.rs"]
lib = C / (
    "target/release/libhpx_clarabel_core.dylib"
    if platform.system() == "Darwin"
    else "target/release/libhpx_clarabel_core.so"
)
record = dict(
    library=str(lib.relative_to(C)),
    clarabel_version="0.11.1",
    abi=1,
    build_seconds=elapsed,
    build_kind="cargo invocation; cached dependencies and artifacts may be reused",
    rustc=subprocess.check_output(["rustc", "--version"], env=env, text=True).strip(),
    source_hashes={f: hashlib.sha256((C / f).read_bytes()).hexdigest() for f in files},
    library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
)
(C / "build.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
