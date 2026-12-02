"""Experimental opt-in migration. Never enabled by the ordinary batch entrypoint."""

import ast
import time

from .reference import (
    assembly_range,
    assert_pack_equal,
    compile_function,
    reference_pack,
    source_function,
)


def install(common, mode="cpp", metrics=None):
    if mode not in {"reference", "cpp", "shadow"}:
        raise ValueError(mode)
    if getattr(common.solve_clarabel_qp_step, "_native_exact", False):
        raise RuntimeError("Install once in a fresh process")
    if common.solve_clarabel_qp_step.__code__.co_filename != common.__file__:
        raise RuntimeError("Do not mix exact migration with another backend/wrapper")
    from .constraints import assemble, library

    if mode != "reference":
        library()
    metrics = {} if metrics is None else metrics

    def pack(*args):
        start = time.perf_counter()
        if mode == "reference":
            result = reference_pack(*args)
        elif mode == "cpp":
            result = assemble(*args)
        else:
            expected = reference_pack(*args)
            result = assemble(*args)
            assert_pack_equal(expected, result)
        metrics["constraint_pack_seconds"] = (
            metrics.get("constraint_pack_seconds", 0) + time.perf_counter() - start
        )
        metrics["constraint_pack_calls"] = metrics.get("constraint_pack_calls", 0) + 1
        return result

    fn = source_function()
    a, b = assembly_range(fn)
    fn.body[a:b] = ast.parse(
        "A_sparse, b, cones = _exact_pack(lower, upper, ineq_A, ineq_b, soft_rows, l2_groups)"
    ).body
    namespace = dict(common.__dict__)
    namespace["_exact_pack"] = pack
    replacement = compile_function(fn, namespace, "<native-exact-" + mode + ">")
    replacement._native_exact = True
    common.solve_clarabel_qp_step = replacement
    return metrics
