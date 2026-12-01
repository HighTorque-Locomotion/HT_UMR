"""Same conic matrices in one assembly pass; native fallback for soft slacks."""

import ast, inspect, textwrap, linecache
import numpy as np
from scipy import sparse
import clarabel


def assemble_no_slack(P, lower, upper, ineq_A, ineq_b, l2_groups):
    n = P.shape[0]
    up = np.flatnonzero(np.isfinite(upper))
    lo = np.flatnonzero(np.isfinite(lower))
    groups = []
    for ids, radius, label in l2_groups:
        ids = np.asarray(ids, dtype=np.int32)
        ids = ids[(ids >= 0) & (ids < n)]
        if len(ids):
            groups.append((ids, radius))
    linear = len(up) + len(lo) + len(ineq_b)
    rows = linear + sum(len(ids) + 1 for ids, _ in groups)
    A = np.zeros((rows, n))
    b = np.zeros(rows)
    cursor = 0
    for ids, sign, bounds in [(up, 1.0, upper), (lo, -1.0, lower)]:
        A[cursor + np.arange(len(ids)), ids] = sign
        b[cursor : cursor + len(ids)] = sign * bounds[ids]
        cursor += len(ids)
    A[cursor : cursor + len(ineq_b)] = ineq_A
    b[cursor : cursor + len(ineq_b)] = ineq_b
    cursor += len(ineq_b)
    cones = [clarabel.NonnegativeConeT(linear)] if linear else []
    for ids, radius in groups:
        b[cursor] = radius
        A[cursor + 1 + np.arange(len(ids)), ids] = -1.0
        cursor += len(ids) + 1
        cones.append(clarabel.SecondOrderConeT(len(ids) + 1))
    return sparse.csc_matrix(np.triu(P)), sparse.csc_matrix(A), b, cones


def install(common):
    if getattr(common.solve_clarabel_qp_step, "engineering_conic", False):
        return
    tree = ast.parse(textwrap.dedent(inspect.getsource(common.solve_clarabel_qp_step)))
    f = tree.body[0]
    a = next(i for i, n in enumerate(f.body) if ast.unparse(n).startswith("P_sparse ="))
    b = next(i for i, n in enumerate(f.body) if ast.unparse(n).startswith("settings ="))
    branch = ast.parse(
        "if nslack == 0:\n    P_sparse, A_sparse, b, cones = _assemble_conic_no_slack(P, lower, upper, ineq_A, ineq_b, l2_groups)\nelse:\n    pass"
    ).body[0]
    branch.orelse = f.body[a:b]
    f.body = f.body[:a] + [branch] + f.body[b:]
    source = ast.unparse(ast.fix_missing_locations(tree))
    filename = "<engineering-conic>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    common.__dict__["_assemble_conic_no_slack"] = assemble_no_slack
    exec(compile(source, filename, "exec"), common.__dict__)
    common.solve_clarabel_qp_step.engineering_conic = True
