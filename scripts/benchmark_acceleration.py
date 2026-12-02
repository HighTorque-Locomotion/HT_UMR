"""Full-trajectory fresh-state benchmark/audit for sequential surface retargeting.

Usage: python scripts/benchmark_acceleration.py --backend cpp --out OUTPUT --
       --config CONFIG --slots SLOTS [original retarget arguments]
Compilation is separate; loading, imports, preparation and full warmup belong
in initialization. Optional audit overhead is explicitly marked in the report.
"""

import argparse
import ast
import inspect
import json
import runpy
import sys
import textwrap
import time
import types
from pathlib import Path
import numpy as np
from umr_acceleration import BACKENDS, enable


def assembly_function(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    f = tree.body[0]
    i = next(
        i
        for i, n in enumerate(f.body)
        if isinstance(n, ast.Assign) and ast.unparse(n).startswith("settings =")
    )
    f.name = "_assembly"
    f.body = f.body[:i] + ast.parse("return P_sparse,q,A_sparse,b,cones").body
    ns = dict(fn.__globals__)
    exec(compile(ast.fix_missing_locations(tree), "<assembly-audit>", "exec"), ns)
    return ns["_assembly"]


def run_local_region_entry(module, config, prepared, audit_dir, backend, soma_assets):
    """Run production bindings around the instrumented, pinned main function."""
    entry = Path(__file__).parent / "local_regions/retarget.py"
    name = "retarget_smpl_to_humanoid_surface_vector"
    previous = sys.modules.get(name)
    argv = sys.argv
    try:
        sys.modules[name] = module
        sys.argv = [
            str(entry),
            "--config",
            str(config),
            "--prepared",
            str(prepared),
            "--audit-dir",
            str(audit_dir),
            "--backend",
            backend,
        ]
        if soma_assets is not None:
            sys.argv += ["--soma-assets", str(soma_assets)]
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        sys.argv = argv
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="cpp")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Capture float64 states/steps and check every accelerated matrix/distance; not clean speed timing",
    )
    parser.add_argument("--local-region-prepared", type=Path)
    parser.add_argument("--soma-assets", type=Path)
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    forwarded = (
        args.native_args[1:] if args.native_args[:1] == ["--"] else args.native_args
    )
    script = Path(__file__).parent / "retarget_smpl_to_humanoid_surface_vector.py"
    src = script.read_text()
    a = src.index("    forward_qpos_seq, forward_costs = solve_sequence(")
    b = src.index("    output_payload = {", a)
    loop = src[a:b]
    block = (
        """    import copy
    cache_initial=copy.deepcopy((robot_self_penetration_cache,ground_penetration_collision_cache,robot_object_penetration_cache))
    def solve():
"""
        + textwrap.indent(loop, "    ")
        + """        return qpos_seq
    def factory():
        nonlocal data_mj,progress_done,robot_self_penetration_cache,ground_penetration_collision_cache,robot_object_penetration_cache
        data_mj=mujoco.MjData(model)
        progress_done=0
        robot_self_penetration_cache,ground_penetration_collision_cache,robot_object_penetration_cache=copy.deepcopy(cache_initial)
        return solve
    _benchmark(factory, frame_ids)
"""
    )
    module = types.ModuleType("umr_benchmark_entry")
    module.__file__ = str(script)
    poses = []
    steps = []
    audit_counts = dict(qp_matrices=0, source_distance_frames=0)

    def synchronize():
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def benchmark(factory, source_frame_ids):
        report = dict(
            backend=args.backend,
            audit_enabled=args.audit,
            reset_policy="fresh initial pose/contact state for every trajectory",
            rendering=False,
            samples=[],
        )
        for phase in ["warmup"] + [f"repeat{i + 1}" for i in range(args.repeats)]:
            poses.clear()
            steps.clear()
            audit_counts["qp_matrices"] = 0
            start = time.perf_counter()
            solve = factory()
            synchronize()
            prepared = time.perf_counter()
            q = solve()
            synchronize()
            end = time.perf_counter()
            if not np.isfinite(q).all():
                raise RuntimeError("Nonfinite trajectory")
            record = dict(
                phase=phase,
                frames=len(q),
                retarget_seconds=end - prepared,
                mean_frame_ms=(end - prepared) / len(q) * 1000,
                reset_seconds=prepared - start,
            )
            if phase == "warmup":
                report.update(
                    initialization_seconds=end - initialized,
                    setup_seconds=prepared - initialized,
                    warmup_seconds=end - prepared,
                )
            report["samples"].append(record)
            payload = dict(
                qpos=q, frame_indices=np.asarray(source_frame_ids, dtype=np.int32)
            )
            if args.audit:
                payload.update(poses=np.stack(poses), steps=np.stack(steps))
                record["audit_counts"] = dict(audit_counts)
            np.savez_compressed(args.out / f"{phase}.npz", **payload)
            (args.out / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(record), flush=True)

    module._benchmark = benchmark
    sys.argv = [str(script), *forwarded]
    initialized = time.perf_counter()
    exec(
        compile(
            src[:a] + block + "\ntqdm=lambda iterable, **kw: iterable\n",
            str(script),
            "exec",
        ),
        module.__dict__,
    )
    native_assembly = (
        assembly_function(module.common.solve_clarabel_qp_step) if args.audit else None
    )
    if args.audit and args.backend != "native":
        from umr_acceleration import source

        original_distance = source.pair_distances

        def checked_distances(points, i, j):
            result = original_distance(points, i, j)
            np.testing.assert_array_equal(
                result, np.linalg.norm(points[i] - points[j], axis=1).astype(np.float32)
            )
            audit_counts["source_distance_frames"] += 1
            return result

        source.pair_distances = checked_distances
    enable(module, args.backend)
    if args.audit:
        frame = module.solve_frame_body_segment_qp
        qp = module.common.solve_clarabel_qp_step
        fast_assembly = assembly_function(qp)

        def capture_frame(*a, **kw):
            result = frame(*a, **kw)
            poses.append(result[0].copy())
            return result

        def capture_qp(*a, **kw):
            if args.backend != "native":
                expected = native_assembly(*a, **kw)
                actual = fast_assembly(*a, **kw)
                for idx in (0, 2):
                    x, y = expected[idx], actual[idx]
                    if x.shape != y.shape:
                        raise AssertionError("Sparse shape mismatch")
                    for name in ("data", "indices", "indptr"):
                        np.testing.assert_array_equal(
                            getattr(x, name), getattr(y, name)
                        )
                for idx in (1, 3):
                    np.testing.assert_array_equal(expected[idx], actual[idx])
                if [str(c) for c in expected[4]] != [str(c) for c in actual[4]]:
                    raise AssertionError("Cone mismatch")
                audit_counts["qp_matrices"] += 1
            try:
                result = qp(*a, **kw)
            except RuntimeError as error:
                # Keep the failed input and completed prefix; never skip a frame
                # or change the solve to make a validation run succeed.
                from scipy import sparse

                P, q, A, b, cones = native_assembly(*a, **kw)
                sparse.save_npz(args.out / "failed_P.npz", P)
                sparse.save_npz(args.out / "failed_A.npz", A)
                state = inspect.currentframe().f_back.f_locals
                values = {
                    k: np.asarray(state[k])
                    for k in (
                        "qpos",
                        "step_lower",
                        "step_upper",
                        "distances_self",
                        "jacobians_self",
                        "constraint_z",
                        "constraint_slot_ids",
                        "ineq_A",
                        "ineq_b",
                        "ineq_soft_costs_array",
                    )
                    if state.get(k) is not None
                }
                np.savez_compressed(
                    args.out / "failure.npz",
                    q=q,
                    b=b,
                    poses=np.asarray(poses),
                    steps=np.asarray(steps),
                    **values,
                )
                (args.out / "failure.json").write_text(
                    json.dumps(
                        dict(
                            backend=args.backend,
                            error=str(error),
                            completed_frames=len(poses),
                            successful_qp_steps=len(steps),
                            frame_iteration=int(state.get("_iter", -1)),
                            cones=[str(c) for c in cones],
                            audit_counts=dict(audit_counts),
                        ),
                        indent=2,
                    )
                    + "\n"
                )
                raise
            steps.append(result.copy())
            return result

        module.solve_frame_body_segment_qp = capture_frame
        module.common.solve_clarabel_qp_step = capture_qp
    if args.local_region_prepared is None:
        module.main()
    else:
        local_parser = argparse.ArgumentParser(
            description="Local-region benchmark config"
        )
        local_parser.add_argument("--config", required=True, type=Path)
        local = local_parser.parse_args(forwarded)
        run_local_region_entry(
            module,
            local.config,
            args.local_region_prepared,
            args.out / "binding",
            args.backend,
            args.soma_assets,
        )


if __name__ == "__main__":
    main()
