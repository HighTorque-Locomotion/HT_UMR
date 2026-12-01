"""Opt-in acceleration for the unchanged sequential UMR solver."""

import ast
import hashlib
import json
import linecache
from pathlib import Path

BACKENDS = ("native", "cpp", "cpp_core")


def enable(module, backend="cpp"):
    """Install before main(); preserve binding hooks, main(), and CLI semantics.

    Installation is process-local and one-way. Use a fresh process to compare
    backends. The template may be calibrated before solving, but must not be
    modified after a kinematics cache has started using it.
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unknown acceleration backend: {backend}")
    previous = getattr(module, "_umr_acceleration_backend", None)
    if previous is not None:
        if previous != backend:
            raise RuntimeError("Use a fresh process when changing acceleration backend")
        return
    if backend == "native":
        return
    root = Path(__file__).resolve().parent
    pins = json.loads((root / "native_pins.json").read_text())
    script = Path(module.__file__)
    for filename, expected in pins.items():
        if (
            hashlib.sha256((script.parent / filename).read_bytes()).hexdigest()
            != expected
        ):
            raise RuntimeError(
                f"{filename} changed; revalidate acceleration before updating pins"
            )
    from .native import library

    library()
    if backend == "cpp_core":
        from .solver_core import library as core_library

        core_library()
    tree = ast.parse(script.read_text())
    frame = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "solve_frame_body_segment_qp"
    )
    loop = next(
        n
        for n in frame.body
        if isinstance(n, ast.For) and ast.unparse(n.target) == "_iter"
    )
    a = next(
        i for i, n in enumerate(loop.body) if ast.unparse(n).startswith("point_costs =")
    )
    b = next(
        i
        for i, n in enumerate(loop.body)
        if ast.unparse(n).startswith("if self_contact_cost > 0.0")
    )
    loop.body[a:b] = ast.parse(
        "rows, residuals = slot_cache.surface_rows(selected_slot_ids, source_slots, source_slot_normals, source_surface_normal_targets, surface_point_slot_costs, surface_normal_slot_costs)"
    ).body

    class BatchGround(ast.NodeTransformer):
        count = 0

        def visit_For(self, node):
            if ast.unparse(node.iter) == "zip(constraint_z, constraint_slot_ids)":
                self.count += 1
                return ast.parse(
                    "ineq_rows.extend(-slot_cache.point_z_jacobians(constraint_slot_ids))\nineq_bounds.extend(constraint_z - floor_z)\nineq_soft_costs.extend(np.full(len(constraint_slot_ids), ground_slack_cost))"
                ).body
            return self.generic_visit(node)

    ground = BatchGround()
    ground.visit(frame)
    if ground.count != 1:
        raise RuntimeError("Unexpected ground constraint structure")
    source = ast.unparse(
        ast.fix_missing_locations(ast.Module(body=[frame], type_ignores=[]))
    )
    filename = "<umr-accelerated-frame>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    from .kinematics import install as install_kinematics
    from .conic import install as install_conic
    from .source import install as install_source

    install_kinematics(module.common)
    install_conic(module.common)
    if backend == "cpp_core":
        from .solver_core import install as install_core

        install_core(module.common)
    install_source()
    exec(compile(source, filename, "exec"), module.__dict__)
    module._umr_acceleration_backend = backend
