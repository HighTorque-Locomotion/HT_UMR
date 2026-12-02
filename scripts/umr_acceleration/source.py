"""Exact float32 distances, same NumPy sorting/contact selection as original."""

import inspect, sys, hashlib, json
from pathlib import Path
import numpy as np

_indices = {}


def pair_distances(points, i, j):
    from .native import library

    lib = library()
    key = (id(i), id(j))
    if key not in _indices:
        _indices[key] = (
            i,
            j,
            np.ascontiguousarray(i, dtype=np.int32),
            np.ascontiguousarray(j, dtype=np.int32),
        )
    _, _, ii, jj = _indices[key]
    points = np.ascontiguousarray(points, dtype=np.float32)
    out = np.empty(len(ii), dtype=np.float32)
    lib.pair_distance(
        len(ii), points.ctypes.data, ii.ctypes.data, jj.ctypes.data, out.ctypes.data
    )
    return out


def install():
    import source_self_contact as module

    if getattr(
        module.compute_source_self_contact_map_groups, "engineering_distance", False
    ):
        return
    pins = json.loads(Path(__file__).with_name("native_pins.json").read_text())
    if (
        hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        != pins["source_self_contact.py"]
    ):
        raise RuntimeError("Native source contact code changed; revalidate")
    old = module.compute_source_self_contact_map_groups
    src = inspect.getsource(old)
    expr = (
        "np.linalg.norm(points[upper_i] - points[upper_j], axis=1).astype(np.float32)"
    )
    assert src.count(expr) == 1
    module.__dict__["_pair_distances"] = pair_distances
    exec(
        compile(
            src.replace(expr, "_pair_distances(points, upper_i, upper_j)"),
            "<engineering-source-distance>",
            "exec",
        ),
        module.__dict__,
    )
    module.compute_source_self_contact_map_groups.engineering_distance = True
    for name, m in list(sys.modules.items()):
        if (
            name.startswith("retarget_body_segment_")
            and getattr(m, "_compute_source_self_contact_map_groups", None) is old
        ):
            m._compute_source_self_contact_map_groups = (
                module.compute_source_self_contact_map_groups
            )
