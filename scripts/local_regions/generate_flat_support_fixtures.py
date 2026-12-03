"""Generate planted, pivot, toe-roll and one-step regression clips at 30 Hz."""

from pathlib import Path
import argparse
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soma_source import _parse_bvh_hierarchy

up = np.array([0.0, 1.0, 0.0])


def unit(v):
    return v / np.linalg.norm(v)


def align(a, b):
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    return R.from_rotvec(
        v * (np.arctan2(np.linalg.norm(v), a @ b) / max(np.linalg.norm(v), 1e-12))
    ).as_matrix()


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def create(kind, args):
    frame_count = 228
    identity = np.eye(3)
    is_smplx = kind == "smplx"
    if is_smplx:
        body_model = np.load(args.smplx_model, allow_pickle=True)
        rest = body_model["J_regressor"] @ body_model["v_template"]
        parents = body_model["kintree_table"][0].astype(int)
        parents[0] = -1
        offsets = rest.copy()
        offsets[1:] -= rest[parents[1:]]
        offsets[0] = rest[0]
        rest_rotation = np.tile(identity, (len(rest), 1, 1))
        rest_rotation[16] = R.from_rotvec([0, 0, -0.95]).as_matrix()
        rest_rotation[17] = R.from_rotvec([0, 0, 0.95]).as_matrix()
        chains = [[1, 4, 7, 10], [2, 5, 8, 11]]
        arm = 18
    else:
        lines = args.soma_reference.read_text().splitlines()
        joints, motion_line = _parse_bvh_hierarchy(lines)
        names = [j["name"] for j in joints]
        parents = [j["parent"] for j in joints]
        first_frame = np.fromstring(lines[motion_line + 3], sep=" ")
        offsets = []
        rest_rotation = []
        rotation_columns = []
        k = 0
        if names[:2] != ["Root", "Hips"] or any(
            [c for c in j["channels"] if c.endswith("rotation")]
            != ["Zrotation", "Yrotation", "Xrotation"]
            for j in joints
        ):
            raise ValueError(
                "Expected a BONES-SEED SOMA uniform Root/Hips rig with ZYX rotations"
            )
        for j in joints:
            ch = j["channels"]
            ids = [k + i for i, x in enumerate(ch) if x.endswith("rotation")]
            rotation_columns.append(ids)
            rest_rotation.append(
                R.from_euler("ZYX", first_frame[ids], degrees=True).as_matrix()
            )
            offsets.append(
                first_frame[k : k + 3] / 100 if len(ch) == 6 else j["offset"]
            )
            k += len(ch)
        offsets = np.array(offsets)
        rest_rotation = np.array(rest_rotation)
        chains = [
            [names.index(s + j) for j in ("Leg", "Shin", "Foot", "ToeBase")]
            for s in ("Left", "Right")
        ]
        arm = names.index("LeftForeArm")
    rest_position = np.empty_like(offsets)
    world_rotation = rest_rotation.copy()
    for i, par in enumerate(parents):
        if par < 0:
            rest_position[i] = offsets[i]
        else:
            rest_position[i] = rest_position[par] + world_rotation[par] @ offsets[i]
            world_rotation[i] = world_rotation[par] @ rest_rotation[i]
    centers = rest_position[[x[2] for x in chains]]
    toe_directions = rest_position[[x[3] for x in chains]] - centers
    forward = unit(toe_directions.mean(0) * [1, 0, 1])
    lateral = unit(np.cross(up, forward))
    rows = []
    translations = []
    for frame in range(frame_count):
        # 0:35 planted gesture, 36:72 pivot, 73:108 toe rise, 109:196 one stair up/down.
        pulse = lambda a, b: np.sin(np.pi * np.clip((frame - a) / (b - a), 0, 1)) ** 2
        step = []
        local_rotation = rest_rotation.copy()
        local_rotation[arm] = (
            rest_rotation[arm] @ R.from_rotvec([0, 0.45 * pulse(2, 31), 0]).as_matrix()
        )
        for s in range(len(chains)):
            a = 109 + 19 * s
            b = 158 + 19 * (1 - s)
            u = ease((frame - a) / 17)
            v = ease((frame - b) / 17)
            step.append(
                (u - v) * (0.14 * up + 0.19 * forward)
                + 0.045 * (pulse(a, a + 17) + pulse(b, b + 17)) * up
            )
        shift = (step[0] + step[1]) * 0.5 - 0.09 * up
        for s, (hip, knee, ank, toe) in enumerate(chains):
            turn = R.from_rotvec(
                up * (0.80 * pulse(36, 72) if s == 0 else 0)
            ).as_matrix()
            roll = R.from_rotvec(
                lateral * (0.48 * pulse(73, 108) if s == 1 else 0)
            ).as_matrix()
            change = turn @ roll
            ankle = (
                rest_position[toe]
                + change @ (rest_position[ank] - rest_position[toe])
                + step[s]
            )
            hip_position = rest_position[hip] + shift
            axis = unit(ankle - hip_position)
            length = np.linalg.norm(ankle - hip_position)
            a = np.linalg.norm(offsets[knee])
            b = np.linalg.norm(offsets[ank])
            along = (a * a - b * b + length * length) / (2 * length)
            knee_position = (
                hip_position
                + axis * along
                + unit(forward - axis * (axis @ forward))
                * np.sqrt(max(0, a * a - along * along))
            )
            thigh = (
                align(
                    rest_position[knee] - rest_position[hip],
                    knee_position - hip_position,
                )
                @ world_rotation[hip]
            )
            shin = (
                align(rest_position[ank] - rest_position[knee], ankle - knee_position)
                @ world_rotation[knee]
            )
            local_rotation[hip] = world_rotation[parents[hip]].T @ thigh
            local_rotation[knee] = thigh.T @ shin
            local_rotation[ank] = shin.T @ change @ world_rotation[ank]
        if is_smplx:
            rx = R.from_euler("x", 90, degrees=True)
            local_rotation[0] = rx.as_matrix()
            rows.append(R.from_matrix(local_rotation).as_rotvec().flatten())
            translations.append(rx.apply(shift + rest_position[0]) - rest_position[0])
        else:
            row = first_frame.copy()
            row[6:9] += shift * 100
            for i in [arm, *chains[0][:3], *chains[1][:3]]:
                row[rotation_columns[i]] = R.from_matrix(local_rotation[i]).as_euler(
                    "ZYX", degrees=True
                )
            rows.append(row)
    if is_smplx:
        # Put the neutral SMPL-X sole on z=0 before applying the generated joint motion.
        np.savez(
            args.output / "generated.npz",
            poses=np.float32(rows),
            trans=np.float32(translations)
            - [0, 0, float(body_model["v_template"][:, 1].min())],
            gender="neutral",
            betas=np.zeros(10),
            mocap_framerate=30,
        )
    else:
        dest = args.output / "motions_uniform/bvh/generated.bvh"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w") as f:
            f.write(
                "\n".join(lines[: motion_line + 1])
                + f"\nFrames: {frame_count}\nFrame Time: 0.033333333333\n"
            )
            np.savetxt(f, rows, fmt="%.7f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smplx-model", required=True, type=Path)
    parser.add_argument("--soma-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for kind in ("smplx", "soma"):
        create(kind, args)
