"""Validated NumPy/CSC boundary around a copy-only C++ assembler."""

import ctypes as ct
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import clarabel
import numpy as np
from scipy import sparse

CSC_INDEX_LIMIT = np.iinfo(np.int32).max


@lru_cache(maxsize=1)
def library():
    root = Path(__file__).resolve().parent
    record = json.loads((root / "build.json").read_text())
    binary = root / record["library"]
    if (
        hashlib.sha256((root / "constraints.cpp").read_bytes()).hexdigest()
        != record["source_sha256"]
        or hashlib.sha256(binary.read_bytes()).hexdigest() != record["binary_sha256"]
    ):
        raise RuntimeError("Native assembler changed; rebuild/revalidate")
    lib = ct.CDLL(str(binary))
    lib.pack_constraints.argtypes = (
        [ct.c_int] * 3 + [ct.c_void_p] * 8 + [ct.c_int] * 2 + [ct.c_void_p] * 4
    )
    lib.pack_constraints.restype = ct.c_int
    return lib


def assemble(lower, upper, ineq_A, ineq_b, soft_rows, l2_groups):
    if np.ndim(lower) != 1 or np.ndim(upper) != 1:
        # Preserve even unusual original broadcast/exception behavior exactly.
        from .reference import reference_pack

        return reference_pack(lower, upper, ineq_A, ineq_b, soft_rows, l2_groups)
    lower = np.require(lower, dtype=np.float64, requirements=["C", "A"])
    upper = np.require(upper, dtype=np.float64, requirements=["C", "A"])
    a = np.require(ineq_A, dtype=np.float64, requirements=["C", "A"])
    rhs = np.require(ineq_b, dtype=np.float64, requirements=["C", "A"])
    soft = np.require(soft_rows, dtype=np.uint8, requirements=["C", "A"])
    if upper.shape != lower.shape:
        raise ValueError("Bound shape mismatch")
    n = len(lower)
    if (
        a.ndim != 2
        or a.shape[1] != n
        or rhs.shape != (len(a),)
        or soft.shape != rhs.shape
    ):
        raise ValueError("Inequality shape mismatch")
    if np.any(soft > 1):
        raise ValueError("Soft mask must be boolean")
    groups = []
    radii = []
    offsets = [0]
    for ids, radius, _label in l2_groups:
        ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        ids = ids[(ids >= 0) & (ids < n)]
        if len(ids):
            groups.append(ids)
            radii.append(radius)
            offsets.append(offsets[-1] + len(ids))
    ns = int(np.count_nonzero(soft))
    bounds = int(
        np.count_nonzero(np.isfinite(lower)) + np.count_nonzero(np.isfinite(upper))
    )
    linear = bounds + ns + len(a)
    rows = linear + len(groups) + offsets[-1]
    nnz = bounds + 2 * ns + int(np.count_nonzero(a)) + offsets[-1]
    if max(n + ns, rows, nnz, offsets[-1]) >= CSC_INDEX_LIMIT:
        from .reference import reference_pack

        return reference_pack(lower, upper, ineq_A, ineq_b, soft_rows, l2_groups)
    ids = np.concatenate(groups) if groups else np.empty(0, dtype=np.int32)
    offsets = np.asarray(offsets, dtype=np.int32)
    radii = np.asarray(radii, dtype=np.float64)
    ptr = np.empty(n + ns + 1, dtype=np.int32)
    indices = np.empty(nnz, dtype=np.int32)
    values = np.empty(nnz, dtype=np.float64)
    b = np.empty(rows, dtype=np.float64)
    arrays = [lower, upper, a, rhs, soft, offsets, ids, radii]
    code = library().pack_constraints(
        n,
        len(a),
        len(groups),
        *[x.ctypes.data for x in arrays],
        rows,
        nnz,
        *[x.ctypes.data for x in [ptr, indices, values, b]],
    )
    if code:
        raise RuntimeError(f"Native constraint assembler error {code}")
    cones = [clarabel.NonnegativeConeT(linear)] if linear else []
    cones.extend(clarabel.SecondOrderConeT(len(g) + 1) for g in groups)
    return sparse.csc_matrix((values, indices, ptr), shape=(rows, n + ns)), b, cones
