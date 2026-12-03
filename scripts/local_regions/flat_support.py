"""Optional PiPlus 0908 flat-ground double-support correction, in robot metres."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import mujoco
import numpy as np
from scipy.optimize import least_squares


def sole_tracks(template_points, world_points, labels, part_ids):
    """Track fixed material points on the underside of each source foot."""
    tracks = []
    for part in ("leftFoot", "rightFoot"):
        ids = np.flatnonzero(labels == part_ids[part])
        if len(ids) < 12:
            raise ValueError(f"Insufficient {part} correspondence points")
        height = template_points[ids, 1]  # Both calibrated templates are Y-up.
        ids = ids[height <= np.quantile(height, 0.25)]
        tracks.append(world_points[:, ids].copy())
    return tracks


def support_weights(tracks, fps):
    """Require both entire soles to stay low, level and stationary."""
    count = len(tracks[0])
    weights = np.zeros(count)
    if count < 2:
        return weights
    eligible = np.ones(count, dtype=bool)
    for points in tracks:
        height = points[:, :, 2]
        speed = np.linalg.norm(np.diff(points, axis=0), axis=2).max(axis=1) * fps
        slow = speed < 0.035
        eligible &= np.r_[True, slow] & np.r_[slow, True]
        eligible &= (abs(np.median(height, axis=1)) < 0.018) & (
            np.ptp(height, axis=1) < 0.014
        )
    edges = np.flatnonzero(np.diff(np.r_[False, eligible, False]))
    for start, stop in edges.reshape(-1, 2):
        if stop - start < max(3, np.ceil(0.30 * fps)):
            continue
        # Veto cumulative slow pivots and creeping steps as well as fast motion.
        if any(
            np.linalg.norm(np.ptp(p[start:stop], axis=0), axis=1).max() > 0.004
            for p in tracks
        ):
            continue
        idx = np.arange(start, stop)
        ramp = np.ones(len(idx))
        if start:
            ramp = np.minimum(ramp, (idx - start) / (0.18 * fps))
        if stop < count:
            ramp = np.minimum(ramp, (stop - 1 - idx) / (0.18 * fps))
        weights[idx] = ramp**2 * (3 - 2 * ramp)
    return weights


def correct(model, poses, tracks, fps):
    if model.nq != 29 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected the 22DOF PiPlus 0908 and positive output fps")
    if poses.ndim != 2 or poses.shape[1] != model.nq or not np.isfinite(poses).all():
        raise ValueError("Invalid baseline trajectory")
    if len(tracks) != 2 or any(
        len(p) != len(poses) or not np.isfinite(p).all() for p in tracks
    ):
        raise ValueError("Invalid source support tracks")
    weights = support_weights(tracks, fps)
    result = poses.copy()
    data = mujoco.MjData(model)
    sides = ("l", "r")
    markers = np.array(
        [
            [
                model.body(f"{s}_foot_contact_{point}").id
                for point in ("front_outer", "rear_outer", "rear_inner")
            ]
            for s in sides
        ]
    )
    joints = [
        model.joint(f"{s}_{name}_joint").id
        for s in sides
        for name in (
            "hip_pitch",
            "hip_roll",
            "thigh",
            "calf",
            "ankle_pitch",
            "ankle_roll",
        )
    ]
    ankles = {model.body(f"{s}_ankle_roll_link").id for s in sides}
    capsules = np.flatnonzero(
        np.isin(model.geom_bodyid, list(ankles))
        & (model.geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE))
    )
    if len(capsules) != 8:
        raise ValueError("Expected the eight sole capsules of PiPlus 40V 0908")
    cols = np.r_[0:3, model.jnt_qposadr[joints]]
    dofs = np.r_[0:3, model.jnt_dofadr[joints]]
    lower = np.r_[[-np.inf] * 3, model.jnt_range[joints, 0]]
    upper = np.r_[[np.inf] * 3, model.jnt_range[joints, 1]]
    reg = np.r_[[0.06] * 3, [0.008] * 12]

    def forward(pose):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        return data.xpos[markers].copy()

    for start, stop in np.flatnonzero(
        np.diff(np.r_[False, weights > 0, False])
    ).reshape(-1, 2):
        middle = (start + stop - 1) // 2
        # Preserve the calibrated sole triangle and its median-frame heading.
        anchor = forward(poses[middle])
        for side, ids in enumerate(markers):
            local = model.body_pos[ids, :2]
            world = anchor[side, :, :2]
            u, _, vt = np.linalg.svd(
                (local - local.mean(0)).T @ (world - world.mean(0))
            )
            rot = u @ np.diag([1.0, np.linalg.det(u @ vt)]) @ vt
            anchor[side, :, :2] = (local - local.mean(0)) @ rot + world.mean(0)
        anchor[:, :, 2] = 0.0
        for i in range(start, stop):
            original = poses[i].astype(float)
            initial = forward(original)
            target = initial + weights[i] * (anchor - initial)

            def place(x):
                pose = original.copy()
                pose[cols] = x
                return forward(pose)

            def residual(x):
                return np.r_[(place(x) - target).ravel(), reg * (x - original[cols])]

            def jacobian(x):
                place(x)
                rows = []
                for body in markers.flat:
                    jp = np.empty((3, model.nv))
                    mujoco.mj_jacBody(model, data, jp, None, body)
                    rows.append(jp[:, dofs])
                return np.vstack([*rows, np.diag(reg)])

            fit = least_squares(
                residual,
                np.clip(original[cols], lower, upper),
                jac=jacobian,
                bounds=(lower, upper),
                max_nfev=45,
            )
            if not np.isfinite(fit.x).all() or not fit.success:
                raise RuntimeError(f"Flat support IK failed at output frame {i}")
            result[i, cols] = fit.x
            forward(result[i])
            bottom = (
                data.geom_xpos[capsules, 2]
                - model.geom_size[capsules, 0]
                - model.geom_size[capsules, 1] * abs(data.geom_xmat[capsules, 8])
            )
            result[i, 2] += weights[i] * max(0.0, -bottom.min())
    return result, weights


def save_variant(path, baseline, model, tracks):
    path = Path(path)
    with np.load(baseline, allow_pickle=True) as src:
        payload = dict(src)
    poses, weights = correct(
        model, payload["qpos"], tracks, float(payload["fps"].item())
    )
    payload.update(qpos=poses, flat_support_weight=weights)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz") as tmp:
        np.savez_compressed(tmp, **payload)
        tmp.flush()
        os.link(tmp.name, path)  # Publish complete output only, never overwrite.
