"""Trace deterministic boundaries. Timings are separate from equality records."""

import functools
import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse


def fingerprint(value):
    if sparse.issparse(value):
        return {
            "shape": list(value.shape),
            "format": value.format,
            **{
                k: fingerprint(getattr(value, k)) for k in ["indptr", "indices", "data"]
            },
        }
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays cannot be used for strict audit")
        return {
            "shape": list(value.shape),
            "dtype": value.dtype.str,
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
    if isinstance(value, (float, np.floating)):
        return {"float64": np.float64(value).tobytes().hex()}
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, dict):
        return {
            str(k): fingerprint(v)
            for k, v in sorted(value.items(), key=lambda p: str(p[0]))
        }
    if isinstance(value, (list, tuple)):
        return [fingerprint(v) for v in value]
    if value is None or isinstance(value, (str, bool)):
        return value
    raise TypeError(f"Unsupported audit type {type(value)}")


class Audit:
    def __init__(self, path=None):
        self.file = Path(path).open("w") if path else None  # noqa: SIM115 - closed by experiment finally
        self.metrics = {}
        self.events = 0

    def event(self, kind, **fields):
        if self.file:
            self.file.write(
                json.dumps({"event": kind, **fingerprint(fields)}, sort_keys=True)
                + "\n"
            )
            self.events += 1

    def add(self, name, elapsed):
        self.metrics[name + "_seconds"] = (
            self.metrics.get(name + "_seconds", 0) + elapsed
        )
        self.metrics[name + "_calls"] = self.metrics.get(name + "_calls", 0) + 1

    def close(self):
        if self.file:
            self.file.close()

    def install(self, retarget):
        common = retarget.common
        solver_class = common.clarabel.DefaultSolver
        audit = self

        class Solver:
            def __init__(self, P, q, A, b, cones, settings):
                audit.event(
                    "solver_input",
                    P=P,
                    q=q,
                    A=A,
                    b=b,
                    cones=[(type(c).__name__, c.dim) for c in cones],
                    settings=str(settings),
                )
                start = time.perf_counter()
                self.inner = solver_class(P, q, A, b, cones, settings)
                audit.add("solver_setup", time.perf_counter() - start)

            def solve(self):
                start = time.perf_counter()
                r = self.inner.solve()
                audit.add("solver_solve", time.perf_counter() - start)
                audit.event(
                    "solver_output",
                    status=str(r.status),
                    iterations=r.iterations,
                    x=np.asarray(r.x),
                    s=np.asarray(r.s),
                    z=np.asarray(r.z),
                    obj_val=r.obj_val,
                    obj_val_dual=r.obj_val_dual,
                    r_prim=r.r_prim,
                    r_dual=r.r_dual,
                )
                return r

        common.clarabel.DefaultSolver = Solver
        qp = common.solve_clarabel_qp_step

        @functools.wraps(qp)
        def qp_wrapper(*args, **kwargs):
            audit.event("qp_input", args=args, kwargs=kwargs)
            start = time.perf_counter()
            try:
                result = qp(*args, **kwargs)
            except Exception as exc:
                audit.event("qp_error", type=type(exc).__name__, message=str(exc))
                raise
            finally:
                audit.add("qp_total", time.perf_counter() - start)
            audit.event("qp_output", dq=result)
            return result

        common.solve_clarabel_qp_step = qp_wrapper
        frame = retarget.solve_frame_body_segment_qp
        signature = inspect.signature(frame)

        @functools.wraps(frame)
        def frame_wrapper(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            fields = {
                k: values[k]
                for k in [
                    "qpos_init",
                    "qpos_prev",
                    "qpos_prev2",
                    "ground_contact_anchor_state",
                    "iters",
                ]
            }
            audit.event("frame_input", **fields)
            start = time.perf_counter()
            try:
                result = frame(*args, **kwargs)
            except Exception as exc:
                audit.event("frame_error", type=type(exc).__name__, message=str(exc))
                raise
            finally:
                audit.add("frame_total", time.perf_counter() - start)
            audit.event(
                "frame_output",
                result=result,
                anchors=values["ground_contact_anchor_state"],
            )
            return result

        retarget.solve_frame_body_segment_qp = frame_wrapper
