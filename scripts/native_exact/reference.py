"""Extract the unchanged reference assembly; strict comparisons never use tolerances."""

import ast
import copy
import hashlib
from pathlib import Path

import numpy as np
import smpl_surface_retarget_common as common

SOURCE_SHA256 = "10fb5bc1bcb970b736b98f65cf9be5eaa28005e615f2c2672bb39cb31e24a211"


def source_function():
    path = Path(common.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError(
            "Reference source changed; revalidate before changing the pin"
        )
    tree = ast.parse(path.read_text())
    return copy.deepcopy(
        next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "solve_clarabel_qp_step"
        )
    )


def assembly_range(fn):
    a = next(
        i
        for i, n in enumerate(fn.body)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "eye_dq"
    )
    b = next(
        i
        for i, n in enumerate(fn.body)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "settings"
    )
    return a, b


def compile_function(fn, namespace, filename):
    tree = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    exec(compile(tree, filename, "exec"), namespace)  # noqa: S102 - AST comes only from hash-pinned local source
    return namespace[fn.name]


def make_reference():
    original = source_function()
    a, b = assembly_range(original)
    fn = ast.parse(
        "def reference_pack(lower, upper, ineq_A, ineq_b, soft_rows, l2_groups):\n nvar=len(lower)\n nslack=int(np.count_nonzero(soft_rows))\n ntotal=nvar+nslack"
    ).body[0]
    fn.body += original.body[a:b] + ast.parse("return A_sparse, b, cones").body
    return compile_function(fn, dict(common.__dict__), "<exact-reference-pack>")


reference_pack = make_reference()


def assert_array_equal(a, b, label):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
        detail = ""
        if a.dtype == b.dtype and a.shape == b.shape and a.dtype.kind in "fiu":
            ids = np.flatnonzero(
                a.reshape(-1).view(np.uint8) != b.reshape(-1).view(np.uint8)
            )
            detail = f"; first byte difference={int(ids[0]) if len(ids) else None}"
        raise AssertionError(
            f"{label} differs: {a.dtype}/{a.shape} vs {b.dtype}/{b.shape}{detail}"
        )


def assert_pack_equal(left, right):
    A, b, cones = left
    B, c, other = right
    if A.shape != B.shape:
        raise AssertionError("A shape differs")
    for key in ["indptr", "indices", "data"]:
        assert_array_equal(getattr(A, key), getattr(B, key), "A." + key)
    assert_array_equal(b, c, "b")
    if [(type(x).__name__, x.dim) for x in cones] != [
        (type(x).__name__, x.dim) for x in other
    ]:
        raise AssertionError("cone order/dim differs")
