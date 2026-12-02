"""Validated batch kinematics and surface rows; template immutable while solving."""

import numpy as np
from .native import library


def batch(model, data, bodies, points, normals):
    lib = library()
    bodies = np.ascontiguousarray(bodies, dtype=np.int32)
    points = np.ascontiguousarray(points, dtype=np.float64)
    normals = np.ascontiguousarray(normals, dtype=np.float64)
    n = len(bodies)
    if points.shape != (n, 3) or normals.shape != (n, 3):
        raise ValueError("Invalid batch point/normal shape")
    if np.any((bodies < 0) | (bodies >= model.nbody)):
        raise ValueError("Invalid body index")
    jp = np.zeros((n, 3, model.nv))
    jr = np.zeros_like(jp)
    jn = np.zeros_like(jp)
    lib.batch_jac(
        model._address,
        data._address,
        n,
        *[a.ctypes.data for a in [bodies, points, normals, jp, jr, jn]],
    )
    return jp, jr, jn


def install(common):
    library()
    original = common.TemplateSlotKinematicsCache
    if getattr(original, "engineering", False):
        return

    class Cache(original):
        engineering = True

        def __init__(self, model, data, template):
            super().__init__(model, data, template)
            self.dense_points = None
            self.dense_normals = None

        def points(self, ids):
            if self.dense_points is None:
                self.dense_points = geometry(
                    self.data,
                    self.template,
                    np.arange(len(self.template["geom_ids"]), dtype=np.int32),
                    False,
                )
            return self.dense_points[np.asarray(ids, dtype=np.int32)]

        def point(self, i):
            return self.points([i])[0]

        def normals(self, ids):
            if self.dense_normals is None:
                self.dense_normals = geometry(
                    self.data,
                    self.template,
                    np.arange(len(self.template["geom_ids"]), dtype=np.int32),
                    True,
                )
                self.dense_normals /= np.maximum(
                    np.linalg.norm(self.dense_normals, axis=1, keepdims=True), 1e-12
                )
            return self.dense_normals[np.asarray(ids, dtype=np.int32)]

        def normal(self, i):
            return self.normals([i])[0]

        def points_z(self, ids):
            return self.points(ids)[:, 2]

        def ensure(self, ids):
            missing = np.asarray(
                [int(i) for i in ids if int(i) not in self._jacobians], dtype=np.int32
            )
            if len(missing) == 0:
                return
            missing = np.unique(missing)
            points = self.points(missing)
            normals = self.normals(missing)
            bodies = self.model.geom_bodyid[self.template["geom_ids"][missing]]
            jp, jr, jn = batch(self.model, self.data, bodies, points, normals)
            for k, i in enumerate(missing):
                self._jacobians[int(i)] = (jp[k], jr[k])
                self._normal_jacobians[int(i)] = jn[k]

        def point_z_jacobians(self, ids):
            self.ensure(ids)
            return np.asarray([self._jacobians[int(i)][0][2] for i in ids])

        def point_rotation_jacobians(self, i):
            return super().point_rotation_jacobians(i)

        def normal_jacobian(self, i):
            return super().normal_jacobian(i)

        def surface_rows(
            self, ids, source_points, source_normals, targets, point_costs, normal_costs
        ):
            ids = np.asarray(ids, dtype=np.int32)
            self.ensure(ids)
            points = self.points(ids)
            pcs = np.asarray(point_costs, dtype=np.float64).reshape(-1)
            pc = np.zeros(len(ids))
            valid = ids < len(pcs)
            pc[valid] = pcs[ids[valid]]
            use = pc > 0
            weights = np.sqrt(pc[use])
            J = np.asarray([self._jacobians[int(i)][0] for i in ids[use]])
            rows = []
            residuals = []
            if use.any():
                rows.append((weights[:, None, None] * J).reshape(-1, self.model.nv))
                residuals.append(
                    (
                        weights[:, None]
                        * (
                            points[use]
                            - np.asarray(source_points, dtype=np.float64)[ids[use]]
                        )
                    ).ravel()
                )
            if source_normals is not None and normal_costs is not None:
                target = np.asarray(
                    source_normals if targets is None else targets, dtype=np.float64
                )
                if len(target) != len(source_normals):
                    raise ValueError("Surface normal target slot count mismatch")
                ncs = np.asarray(normal_costs, dtype=np.float64).reshape(-1)
                nc = np.zeros(len(ids))
                valid = ids < len(ncs)
                nc[valid] = ncs[ids[valid]]
                use = nc > 0
                if use.any():
                    selected = ids[use]
                    w = np.sqrt(nc[use])
                    normal = self.normals(selected)
                    target = target[selected]
                    # Match native per-vector norm (BLAS dot), preserving rounding.
                    lengths = np.maximum(
                        np.sqrt(np.einsum("ij,ij->i", target, target)), 1e-12
                    )
                    target = target / lengths[:, None]
                    J = np.asarray([self._normal_jacobians[int(i)] for i in selected])
                    rows.append((w[:, None, None] * J).reshape(-1, self.model.nv))
                    residuals.append((w[:, None] * (normal - target)).ravel())
            return rows, residuals

    common.TemplateSlotKinematicsCache = Cache
    common.template_points_world_z = lambda data, template, ids: geometry(
        data, template, ids, False
    )[:, 2]


_geometry_arrays = {}


def geometry(data, template, ids, normal):
    lib = library()
    key = (id(template), normal)
    if key not in _geometry_arrays:
        _geometry_arrays[key] = (
            template,
            np.ascontiguousarray(template["geom_ids"], dtype=np.int32),
            np.ascontiguousarray(
                template["local_normals" if normal else "local_pos"], dtype=np.float64
            ),
        )
    _, geoms, local = _geometry_arrays[key]
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    out = np.empty((len(ids), 3))
    lib.geometry(
        len(ids),
        ids.ctypes.data,
        geoms.ctypes.data,
        local.ctypes.data,
        data.geom_xmat.ctypes.data,
        data.geom_xpos.ctypes.data,
        0 if normal else 1,
        out.ctypes.data,
    )
    return out
