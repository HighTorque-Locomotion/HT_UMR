"""Load a locally built library against the current MuJoCo ABI."""

import ctypes
import hashlib
import json
import platform
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parent
_LIB = None


def build_available():
    return (ROOT / "build.json").is_file()


def library():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not build_available():
        raise RuntimeError(
            "Build acceleration first: python scripts/umr_acceleration/build_cpp.py"
        )
    manifest = json.loads((ROOT / "build.json").read_text())
    binary = ROOT / manifest["library"]
    if (
        manifest["mujoco"] != mujoco.__version__
        or manifest["machine"] != platform.machine()
    ):
        raise RuntimeError("MuJoCo/architecture changed; rebuild acceleration")
    for path, expected in [
        (ROOT / "batch.cpp", manifest["source_sha256"]),
        (binary, manifest["library_sha256"]),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(
                "Acceleration source/binary changed; rebuild and revalidate"
            )
    lib = ctypes.CDLL(str(binary))
    lib.batch_jac.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int] + [
        ctypes.c_void_p
    ] * 6
    lib.batch_jac.restype = None
    lib.geometry.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
    )
    lib.geometry.restype = None
    lib.pair_distance.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
    lib.pair_distance.restype = None
    _LIB = lib
    return lib
