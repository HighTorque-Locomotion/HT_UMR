"""Build the isolated exact constraint assembler, recording compiler/source/binary."""

import hashlib
import json
import os
import platform
import shlex
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
mac = platform.system() == "Darwin"
if platform.system() not in ["Linux", "Darwin"]:
    raise RuntimeError("Supported hosts: Linux/macOS")
output = root / ("_constraints_native.dylib" if mac else "_constraints_native.so")
cmd = shlex.split(os.environ.get("CXX", "c++")) + [
    "-O3",
    "-std=c++17",
    "-ffp-contract=off",
    "-fno-fast-math",
    "-fPIC",
    "-dynamiclib" if mac else "-shared",
    str(root / "constraints.cpp"),
    "-o",
    str(output) + ".new",
]
subprocess.run(cmd, check=True)
Path(str(output) + ".new").replace(output)
record = {
    "command": cmd,
    "compiler": subprocess.check_output(
        shlex.split(os.environ.get("CXX", "c++")) + ["--version"], text=True
    ).splitlines()[0],
    "machine": platform.machine(),
    "library": output.name,
    "source_sha256": hashlib.sha256(
        (root / "constraints.cpp").read_bytes()
    ).hexdigest(),
    "binary_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
}
(root / "build.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
