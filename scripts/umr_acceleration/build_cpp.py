"""Build optional C++ kernels using this interpreter's MuJoCo headers/library."""

import hashlib
import json
import os
import platform
import shlex
import subprocess
import time
from pathlib import Path
import mujoco

root = Path(__file__).resolve().parent
mj = Path(mujoco.__file__).resolve().parent
mac = platform.system() == "Darwin"
if platform.system() not in ("Linux", "Darwin"):
    raise RuntimeError("This build script supports Linux and macOS")
libs = sorted(mj.glob("libmujoco*.dylib" if mac else "libmujoco.so*"))
if not libs:
    raise RuntimeError(f"MuJoCo shared library not found in {mj}")
out = root / ("batch.dylib" if mac else "batch.so")
cmd = shlex.split(os.environ.get("CXX", "c++")) + [
    "-O3",
    "-std=c++17",
    "-dynamiclib" if mac else "-shared",
    "-fPIC",
    "-ffp-contract=off",
    "-I" + str(mj / "include"),
    str(root / "batch.cpp"),
    str(libs[0]),
    "-Wl,-rpath," + str(mj),
    "-o",
    str(out) + ".new",
]
start = time.perf_counter()
subprocess.run(cmd, check=True)
Path(str(out) + ".new").replace(out)
record = dict(
    seconds=time.perf_counter() - start,
    command=cmd,
    mujoco=mujoco.__version__,
    machine=platform.machine(),
    library=out.name,
    source_sha256=hashlib.sha256((root / "batch.cpp").read_bytes()).hexdigest(),
    library_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
)
(root / "build.json").write_text(json.dumps(record, indent=2) + "\n")
print(out)
